"""Main window of Volura."""
from __future__ import annotations

import math
import os
import sys
import threading
import time
from dataclasses import replace

import numpy as np
import manifold3d as mf
from PySide6.QtCore import (QObject, QRectF, QSize, Qt, QTimer, QUrl,
                            QVariantAnimation, Signal)
from PySide6.QtGui import (QAction, QActionGroup, QColor, QKeySequence, QPainter,
                           QPen, QDesktopServices)
from PySide6.QtWidgets import (QApplication, QCheckBox, QColorDialog, QComboBox,
                               QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
                               QFontComboBox, QFormLayout, QHBoxLayout,
                               QInputDialog,
                                QLabel, QLineEdit,
                                QMainWindow, QMenu, QMessageBox, QPlainTextEdit,
                                QProgressDialog, QPushButton,
                               QSizePolicy, QSpinBox, QSplitter, QStackedWidget,
                               QTextBrowser, QWidget,
                               QToolBar, QToolButton, QVBoxLayout)

from . import (__version__, abacus, advent, automaton, background, bag_clip, ball_joint, battery_holder,
               bat_box, bed_photo, bearing_block, bird_feeder, birdhouse,
               bin_rack, bit_holder, bookend, boxgen, bracket, braille, calendar_discs,
               cable_chain, cable_clip, cable_comb, cable_gland, cable_winder, calibrations, cam,
               card_holder, cabinet, celtic, chess_pieces,
               coaster, cookie_cutter,
               desk_hook, doll_furniture, door_wedge, drawer_organizer,
               dice_tower, dxf, edge_lit, egg_crate, enclosure, errors, face_text, face_texture, fan_guard,
               filament_clip,
               fileio, french_cleat, flatpack, fold_box, game_board, gcode, gcode_mill,
               gcode_thumbnail, gears,
               gridfinity, grommet,
               hex_key_holder, hinge, hinge_place, hose_adapter, hose_clamp, i18n,
               insect_hotel, joints,
               jigsaw, kaleidoscope, key_rack,
               keyschemes, knob, kumiko, lantern, label_plate, lamp_shade, lattice, linking,
               lithophane,
               loft,
               material_test, marble_run, maze, mobile, soap_dish, screw_jar, snap_fit,
               name_train, napkin_holder,
               nesting, ops, ornament, part_favourites, pegboard, pen_cup, phone_stand, planetary,
               photo_trace, picture_frame, pinhole_camera, periscope, plant_label, plant_pot,
               polygon_box,
               pulley,
               qr,
               plates, printer_link, print_cut, print_history, print_queue, print_watch, puzzles,
               rotary,
               shadow_box,
               sheet3d, sheet_image, sheettools, slice_presets, sliceform, spice_rack, sundial,
               stamp,
               stencil, svg,
               tiling, tissue_box,
               topo_map, toy_car, trebuchet, truss_bridge,
               spacemouse, spiro, spool_adapter, spools, spring, standoff, storage_bin, text3d, theme, threads, tie_mount,
               tool_insert,
               vector_export, vector_import, wall_hook, wind_meter, workers, workspaces, wrap_text,
               wine_rack, xylophone)
from .brep import Entities
from .inference import GeoCache
from .mesh_formats import MESH_EXTENSIONS, is_mesh
from . import repair
from .geom import Plane
from .i18n import tr, tr_noop, trn
from .icons import icon
from .model import ROOT, LOCKED_MSG, Document
from .app_dialogs import (FILAMENT_MATERIALS, FavouritesDialog, ModelInfoDialog, PageDialog,
                          PreferencesDialog, PRINTERS, ShortcutsPanel, SimplifyDialog)
from .bed_photo_dialog import BedCornersDialog
from .panels import (ColorsPanel, EntityInfoPanel, LayerParamsDialog, LayersPanel, MaterialsPanel,
                     OutlinerPanel, PrintCheckPanel, SectionPanel, note, swatch)
from .part_dialogs import (BrailleLabelDialog, CableClipDialog, HingeDialog, KnobDialog,
                           LabelPlateDialog, ProjectBoxDialog, SpurGearDialog, StandoffDialog,
                           Text3DDialog)
from .mill3d_dialog import Mill3DDialog
from .cam_window import CamWorkspace
from .settings import qsettings
from .sheet_dialogs import (AutoArrangeDialog, BoxJointDialog, DogboneCornersDialog, EXPORT_EXT,
                            EXPORT_FILTERS,
                            FitTestDialog, GCODE_DYNAMIC_KEY, GCODE_S_MAX_DEFAULT, GCODE_S_MAX_KEY,
                            HoldingTabsDialog, JobEstimateDialog, LivingHingeDialog,
                            PrintCutExportDialog,
                            RoundCornersDialog, SHEET_EXPORT_KINDS, SheetExportDialog,
                            SheetSettingsDialog, VectorExportDialog, VectorPreview,
                            VentPatternDialog, fmt_time, gcode_export_defaults, pen_export_ext,
                            sheet_export_kind)
from .sheettools import joined_paths
from .sheetview import SheetView
from .tools import TOOL_CLASSES, fmt_deg, format_length, set_length_precision
from .tray import TRAY_WIDTH, Tray
from .vector2d import (SHEET_SPACING, Drawing, MILL_OPS, OP_LABELS, VPath, _transform_meta,
                       default_layer_names, job_estimate, polygon_area)
from .viewport import (FACE_STYLES, HIDDENLINE, MONOCHROME, SHADED, WIREFRAME, Viewport)
from .window_print import PANEL_PRINT_CHECK, PrintMixin, TOOL_INFO
from .window_sheet import SheetMixin
from .window_ui import (MOVED_COMMANDS, OTHER_COMMANDS, PANEL_INFO, PANEL_SECTION,
                        SHORTCUTS_KEY, SOURCE_TEXT, TIP_BASE, UiMixin, clean_text,
                        source_text_of, translation_tables)

#: how narrow the machine next to the view may get in Laser and CNC (pixels)
MACHINE_PANEL_MIN = 380

# The tools of the 2D worksheet; their keys only work in 2D, because in 3D M, Q, S and
# Space belong to the 3D tools. The letters of the drawing tools are the same as in 3D
# (L, R, C, A, F), but they live on the worksheet itself, so the window gets no duplicate
# shortcuts.
class ModeSwitch(QToolButton):
    """The 3D | 2D slide switch at the bottom right: the half of the current mode is blue.

    Unchecked is 3D, checked is 2D; when switching, the blue block slides to the other
    side. The text stays "3D | 2D" for screen readers and shortcuts.
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("modeSwitch")
        self.setCheckable(True)
        self.setText("3D | 2D")
        self.setCursor(Qt.PointingHandCursor)
        self._pos = 0.0                     # 0 = block on 3D, 1 = on 2D
        self._anim = QVariantAnimation(self)
        self._anim.setDuration(140)
        self._anim.valueChanged.connect(self._moved)
        self.toggled.connect(self._slide)

    def sizeHint(self):
        fm = self.fontMetrics()
        return QSize(2 * (fm.horizontalAdvance("3D") + 22), max(22, fm.height() + 8))

    def minimumSizeHint(self):
        return self.sizeHint()

    def _moved(self, value):
        self._pos = float(value)
        self.update()

    def _slide(self, checked):
        target = 1.0 if checked else 0.0
        self._anim.stop()
        if not self.isVisible():
            self._moved(target)
            return
        self._anim.setStartValue(self._pos)
        self._anim.setEndValue(target)
        self._anim.start()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(1.0, 2.0, -1.0, -2.0)
        radius = r.height() / 2.0
        p.setPen(QPen(theme.qcolor("switch_border"), 1.0))
        p.setBrush(theme.qcolor("switch_hover" if self.underMouse() else "switch_track"))
        p.drawRoundedRect(r, radius, radius)
        half = r.width() / 2.0
        knob = QRectF(r.left() + 1.5 + self._pos * (half - 1.5), r.top() + 1.5,
                      half - 1.5, r.height() - 3.0)
        p.setPen(Qt.NoPen)
        p.setBrush(theme.qcolor("switch_on"))
        p.drawRoundedRect(knob, knob.height() / 2.0, knob.height() / 2.0)
        font = self.font()
        font.setBold(True)
        p.setFont(font)
        for i, label in enumerate(("3D", "2D")):
            part = QRectF(r.left() + i * half, r.top(), half, r.height())
            active = abs(self._pos - i) < 0.5
            p.setPen(theme.qcolor("switch_on_text" if active else "switch_text"))
            p.drawText(part, Qt.AlignCenter, label)
        p.end()


SHEET_TOOL_INFO = [
    # name in volura.sheettools, label (English, translated at use), help text; the key a
    # tool answers to comes behind the text, from SHEET_TOOL_KEYS (the worksheet has its
    # keys in sheetview.SHEET_KEYS, so its actions have none of their own)
    ("select", tr_noop("Select"), tr("Click a line or drag a box")),
    ("move", tr_noop("Move"), tr("Click a base point and a target, or type a distance")),
    ("rotate", tr_noop("Turn"), tr("Click a center and type an angle in degrees")),
    ("scale", tr_noop("Scale"), tr("Drag from the center or type a factor")),
    ("line", tr_noop("Line"), tr("Click points; click the start point to close")),
    ("rectangle", tr_noop("Rectangle"), tr("Click two corners or type 30;20")),
    ("roundrect", tr_noop("Rounded Rectangle"),
     tr("Rectangle with rounded corners, type the radius with r")),
    ("circle", tr_noop("Circle"), tr("Click or type the center and radius")),
    ("ellipse", tr_noop("Ellipse"), tr("Click the center and drag the two semi-axes")),
    ("arc", tr_noop("Arc"), tr("Arc through three points")),
    ("centerarc", tr_noop("Arc Around Center"), tr("Center, radius and angle of the arc")),
    ("polygon", tr_noop("Polygon"), tr("Center and radius; type the number of sides like 6s")),
    ("text", tr_noop("Text"), tr("Place the outlines of text on the worksheet")),
    ("offset", tr_noop("Offset"), tr("Move a closed outline inward or outward")),
]

#: the key each worksheet tool answers to, shown behind its help text; the same in every
#: keyboard scheme, because the worksheet keeps its own keys
SHEET_TOOL_KEYS = {"select": "Space", "move": "M", "rotate": "Q", "scale": "S", "line": "L",
                   "rectangle": "R", "roundrect": "N", "circle": "C", "ellipse": "E",
                   "arc": "A", "centerarc": "B", "polygon": "P", "text": "T", "offset": "F"}

# The panels of the Default Tray. The Tray knows a panel by its translated title (that is
# what it shows); these English names are the stable keys in the code, used through tr().
PANEL_MATERIALS = tr_noop("Materials")
PANEL_COLORS = tr_noop("Colors")
PANEL_OUTLINER = tr_noop("Outliner")
PANEL_LAYERS = tr_noop("Layers")
# Help > Sponsor Volura… and the About box: the GitHub Sponsors page of the maker of Volura
SPONSOR_URL = "https://github.com/sponsors/Lexvdpoel"

PANELS = (PANEL_INFO, PANEL_COLORS, PANEL_MATERIALS, PANEL_OUTLINER, PANEL_PRINT_CHECK,
          PANEL_LAYERS, PANEL_SECTION)

# Draw > Parts: every part of the model in the category whose submenu it stands in, by the
# name of its action. A category is sorted by the English name of its parts and the four
# categories keep this order; a new part is added here, in its category, and the menu, the
# shortcut paths and the tests of tests/test_parts_menu.py follow from the table.
PART_CATEGORIES = (
    (tr_noop("&Mechanical"), ("a_bearing_block", "a_bracket", "a_grommet", "a_fan_guard",
                              "a_filament_clip",
                              "a_funnel_adapter", "a_hinge_on_faces", "a_hose_adapter", "a_hose_clamp", "a_knob",
                              "a_planetary_gearbox",
                              "a_print_ball_joint", "a_print_hinge",
                              "a_snap_fit",
                              "a_spool_adapter", "a_spring", "a_spur_gear_3d", "a_standoff",
                              "a_timing_pulley")),
    (tr_noop("&Cables"), ("a_cable_chain", "a_cable_clip", "a_cable_comb", "a_cable_gland",
                          "a_cable_winder", "a_tie_mount")),
    (tr_noop("&Storage"), ("a_battery_holder", "a_bin_rack", "a_bit_holder",
                           "a_drawer_organizer", "a_gridfinity", "a_hex_key_holder",
                           "a_card_holder", "a_pegboard", "a_project_box", "a_screw_jar",
                           "a_storage_bin", "a_tool_insert")),
    (tr_noop("&Home and Desk"), ("a_bag_clip", "a_braille_label", "a_coaster", "a_cookie_cutter",
                                 "a_desk_hook", "a_door_wedge", "a_french_cleat", "a_kaleidoscope",
                                 "a_label_plate",
                                 "a_lamp_shade",
                                 "a_lithophane",
                                 "a_pen_cup", "a_phone_stand", "a_plant_label", "a_plant_pot",
                                 "a_qr_code_tag", "a_soap_dish", "a_wall_hook", "a_wind_meter")),
)


class Settings:
    def __init__(self):
        self.q = qsettings()
        self.bed_size = tuple(float(v) for v in self.q.value("bed_size", [256, 256, 256]))
        self.show_grid = self._bool("show_grid", True)
        self.show_axes = self._bool("show_axes", True)
        self.show_view_cube = self._bool("show_view_cube", True)
        self.show_edges = self._bool("show_edges", True)
        self.xray = self._bool("xray", False)
        self.show_overhangs = self._bool("show_overhangs", False)
        try:
            self.overhang_limit = int(self.q.value("overhang_limit", 45))
        except (TypeError, ValueError):
            self.overhang_limit = 45
        self.overhang_limit = max(0, min(89, self.overhang_limit))
        self.show_thin_walls = self._bool("show_thin_walls", False)
        try:
            self.min_wall = float(self.q.value("min_wall", 0.8))
        except (TypeError, ValueError):
            self.min_wall = 0.8
        if not 0.1 <= self.min_wall <= 10.0:
            self.min_wall = 0.8            # two lines of a 0.4 mm nozzle is the usual floor
        self.show_tight_fits = self._bool("show_tight_fits", False)
        self.show_collisions = self._bool("show_collisions", False)
        # View > Section: the cut of the view, never of the model or the file. It is not stored
        # and it is off when Volura starts, because a model that is half hidden at start-up
        # looks broken (see volura/section.py).
        self.section_on = False
        self.section_axis = "z"
        self.section_pos = None            # None: the plane stands in the middle of the model
        self.section_flip = False
        self.face_style = str(self.q.value("face_style", SHADED))
        if self.face_style not in FACE_STYLES:
            self.face_style = SHADED
        self.back_edges = self._bool("back_edges", False)
        self.show_hidden = self._bool("show_hidden", False)
        self.show_guides = self._bool("show_guides", True)
        self.hide_rest = self._bool("hide_rest", False)
        self.circle_segments = int(self.q.value("circle_segments", 64))
        self.length_snap = float(self.q.value("length_snap", 1.0))
        try:
            self.length_precision = int(self.q.value("length_precision", 2))
        except (TypeError, ValueError):
            self.length_precision = 2
        if self.length_precision not in (0, 1, 2, 3):
            self.length_precision = 2
        self.current_color = str(self.q.value("current_color", "#d23b3b"))
        self.check_updates = self._bool("check_updates", True)
        self.ask_simplify_import = self._bool("ask_simplify_import", True)
        self.theme = str(self.q.value("theme", theme.SYSTEM))
        if self.theme not in dict(theme.CHOICES):
            self.theme = theme.SYSTEM
        self.colour_blind = self._bool("colour_blind", False)
        try:
            self.line_scale = float(self.q.value("line_scale", 1.0))
        except (TypeError, ValueError):
            self.line_scale = 1.0
        self.line_scale = max(1.0, min(3.0, self.line_scale))
        self.key_scheme = keyschemes.scheme_of(
            str(self.q.value("key_scheme", keyschemes.SKETCHUP)))
        self.spacemouse = self._bool("spacemouse", True)
        try:
            self.spacemouse_speed = float(self.q.value("spacemouse_speed", 1.0))
        except (TypeError, ValueError):
            self.spacemouse_speed = 1.0
        self.spacemouse_speed = max(0.05, min(2.0, self.spacemouse_speed))
        self.filament_material = str(self.q.value("filament_material", "PLA"))
        try:
            self.filament_density = float(self.q.value("filament_density", 1.24))
        except (TypeError, ValueError):
            self.filament_density = 1.24
        self.filament_density = max(0.1, min(20.0, self.filament_density))
        try:
            self.filament_diameter = float(self.q.value("filament_diameter", 1.75))
        except (TypeError, ValueError):
            self.filament_diameter = 1.75
        self.filament_diameter = max(0.5, min(5.0, self.filament_diameter))
        try:
            self.filament_price = float(self.q.value("filament_price", 20.0))
        except (TypeError, ValueError):
            self.filament_price = 20.0
        self.filament_price = max(0.0, min(100000.0, self.filament_price))
        try:
            self.print_shell = float(self.q.value("print_shell", 1.2))
        except (TypeError, ValueError):
            self.print_shell = 1.2
        self.print_shell = max(0.0, min(5.0, self.print_shell))
        try:
            self.print_infill = int(self.q.value("print_infill", 15))
        except (TypeError, ValueError):
            self.print_infill = 15
        self.print_infill = max(0, min(100, self.print_infill))
        try:
            self.elephant_foot_size = float(self.q.value("elephant_foot_size",
                                                         ops.ELEPHANT_FOOT_SIZE))
        except (TypeError, ValueError):
            self.elephant_foot_size = ops.ELEPHANT_FOOT_SIZE
        self.elephant_foot_size = max(0.1, min(2.0, self.elephant_foot_size))
        try:
            self.mouse_ear_diameter = float(self.q.value("mouse_ear_diameter",
                                                         ops.MOUSE_EAR_DIAMETER))
        except (TypeError, ValueError):
            self.mouse_ear_diameter = ops.MOUSE_EAR_DIAMETER
        self.mouse_ear_diameter = max(5.0, min(30.0, self.mouse_ear_diameter))
        try:
            self.mouse_ear_height = float(self.q.value("mouse_ear_height", ops.MOUSE_EAR_HEIGHT))
        except (TypeError, ValueError):
            self.mouse_ear_height = ops.MOUSE_EAR_HEIGHT
        self.mouse_ear_height = max(0.1, min(2.0, self.mouse_ear_height))
        try:
            self.lattice_cell = float(self.q.value("lattice_cell", lattice.CELL))
        except (TypeError, ValueError):
            self.lattice_cell = lattice.CELL
        self.lattice_cell = max(lattice.CELL_MIN, min(lattice.CELL_MAX, self.lattice_cell))
        try:
            self.lattice_thickness = float(self.q.value("lattice_thickness", lattice.THICKNESS))
        except (TypeError, ValueError):
            self.lattice_thickness = lattice.THICKNESS
        self.lattice_thickness = max(lattice.THICKNESS_MIN,
                                     min(lattice.THICKNESS_MAX, self.lattice_thickness))
        try:
            self.lattice_shell = float(self.q.value("lattice_shell", lattice.SHELL))
        except (TypeError, ValueError):
            self.lattice_shell = lattice.SHELL
        self.lattice_shell = max(lattice.SHELL_MIN, min(lattice.SHELL_MAX, self.lattice_shell))
        self.lattice_open_bottom = self._bool("lattice_open_bottom", False)
        self.screw_hole_size = str(self.q.value("screw_hole_size", "M3"))
        if self.screw_hole_size not in threads.SCREW_HOLES:
            self.screw_hole_size = "M3"
        self.screw_hole_kind = str(self.q.value("screw_hole_kind", "through"))
        if self.screw_hole_kind not in threads.SCREW_HOLE_KINDS:
            self.screw_hole_kind = "through"
        try:
            self.screw_hole_clearance = float(self.q.value("screw_hole_clearance",
                                                           threads.DEFAULT_HOLE_CLEARANCE))
        except (TypeError, ValueError):
            self.screw_hole_clearance = threads.DEFAULT_HOLE_CLEARANCE
        self.screw_hole_clearance = max(0.0, min(1.0, self.screw_hole_clearance))
        self.screw_hole_teardrop = self._bool("screw_hole_teardrop", False)
        try:
            self.clearance_test_pin = float(self.q.value("clearance_test_pin", 5.0))
        except (TypeError, ValueError):
            self.clearance_test_pin = 5.0
        self.clearance_test_pin = max(2.0, min(20.0, self.clearance_test_pin))
        try:
            self.clearance_test_first = float(self.q.value("clearance_test_first", 0.0))
        except (TypeError, ValueError):
            self.clearance_test_first = 0.0
        self.clearance_test_first = max(0.0, min(1.0, self.clearance_test_first))
        try:
            self.clearance_test_step = float(self.q.value("clearance_test_step", 0.1))
        except (TypeError, ValueError):
            self.clearance_test_step = 0.1
        self.clearance_test_step = max(0.05, min(0.5, self.clearance_test_step))
        try:
            self.clearance_test_count = int(float(self.q.value("clearance_test_count", 6)))
        except (TypeError, ValueError):
            self.clearance_test_count = 6
        self.clearance_test_count = max(2, min(10, self.clearance_test_count))
        try:
            self.overhang_test_first = float(self.q.value("overhang_test_first", 30.0))
        except (TypeError, ValueError):
            self.overhang_test_first = 30.0
        self.overhang_test_first = max(0.0, min(85.0, self.overhang_test_first))
        try:
            self.overhang_test_step = float(self.q.value("overhang_test_step", 10.0))
        except (TypeError, ValueError):
            self.overhang_test_step = 10.0
        self.overhang_test_step = max(1.0, min(45.0, self.overhang_test_step))
        try:
            self.overhang_test_count = int(float(self.q.value("overhang_test_count", 6)))
        except (TypeError, ValueError):
            self.overhang_test_count = 6
        self.overhang_test_count = max(1, min(10, self.overhang_test_count))
        try:
            self.calibration_cube_size = float(self.q.value("calibration_cube_size", 20.0))
        except (TypeError, ValueError):
            self.calibration_cube_size = 20.0
        self.calibration_cube_size = max(10.0, min(50.0, self.calibration_cube_size))
        self.calibration_cube_letters = self._bool("calibration_cube_letters", True)
        try:
            self.calibration_cube_depth = float(self.q.value("calibration_cube_depth", 0.6))
        except (TypeError, ValueError):
            self.calibration_cube_depth = 0.6
        self.calibration_cube_depth = max(0.4, min(1.2, self.calibration_cube_depth))
        try:
            self.bridge_test_first = float(self.q.value("bridge_test_first", 10.0))
        except (TypeError, ValueError):
            self.bridge_test_first = 10.0
        self.bridge_test_first = max(5.0, min(30.0, self.bridge_test_first))
        try:
            self.bridge_test_step = float(self.q.value("bridge_test_step", 10.0))
        except (TypeError, ValueError):
            self.bridge_test_step = 10.0
        self.bridge_test_step = max(5.0, min(20.0, self.bridge_test_step))
        try:
            self.bridge_test_count = int(float(self.q.value("bridge_test_count", 5)))
        except (TypeError, ValueError):
            self.bridge_test_count = 5
        self.bridge_test_count = max(2, min(8, self.bridge_test_count))
        try:
            self.bridge_test_height = float(self.q.value("bridge_test_height", 8.0))
        except (TypeError, ValueError):
            self.bridge_test_height = 8.0
        self.bridge_test_height = max(4.0, min(20.0, self.bridge_test_height))
        try:
            self.bridge_test_width = float(self.q.value("bridge_test_width", 8.0))
        except (TypeError, ValueError):
            self.bridge_test_width = 8.0
        self.bridge_test_width = max(5.0, min(20.0, self.bridge_test_width))
        try:
            self.stringing_test_towers = int(float(self.q.value("stringing_test_towers", 2)))
        except (TypeError, ValueError):
            self.stringing_test_towers = 2
        self.stringing_test_towers = max(2, min(4, self.stringing_test_towers))
        try:
            self.stringing_test_distance = float(self.q.value("stringing_test_distance", 40.0))
        except (TypeError, ValueError):
            self.stringing_test_distance = 40.0
        self.stringing_test_distance = max(10.0, min(100.0, self.stringing_test_distance))
        try:
            self.stringing_test_height = float(self.q.value("stringing_test_height", 30.0))
        except (TypeError, ValueError):
            self.stringing_test_height = 30.0
        self.stringing_test_height = max(10.0, min(80.0, self.stringing_test_height))
        try:
            self.stringing_test_diameter = float(self.q.value("stringing_test_diameter", 6.0))
        except (TypeError, ValueError):
            self.stringing_test_diameter = 6.0
        self.stringing_test_diameter = max(3.0, min(12.0, self.stringing_test_diameter))
        self.stringing_test_cone = self._bool("stringing_test_cone", True)
        self.temperature_tower_preset = str(self.q.value("temperature_tower_preset", "PLA"))
        if self.temperature_tower_preset not in ("PLA", "PETG", "ABS", "ASA", "TPU"):
            self.temperature_tower_preset = "PLA"
        try:
            self.temperature_tower_start = float(self.q.value("temperature_tower_start", 220.0))
        except (TypeError, ValueError):
            self.temperature_tower_start = 220.0
        self.temperature_tower_start = max(150.0, min(300.0, self.temperature_tower_start))
        try:
            self.temperature_tower_end = float(self.q.value("temperature_tower_end", 190.0))
        except (TypeError, ValueError):
            self.temperature_tower_end = 190.0
        self.temperature_tower_end = max(150.0, min(300.0, self.temperature_tower_end))
        try:
            self.temperature_tower_step = float(self.q.value("temperature_tower_step", 5.0))
        except (TypeError, ValueError):
            self.temperature_tower_step = 5.0
        self.temperature_tower_step = max(1.0, min(15.0, self.temperature_tower_step))
        # an empty firmware or preset says the dialog picks one: a Klipper printer on the network
        # says Klipper, anything else the direct drive preset of that firmware (pressure_advance_test)
        saved = str(self.q.value("pressure_advance_firmware", "") or "")
        self.pressure_advance_firmware = saved if saved in ("klipper", "marlin", "rrf") else ""
        saved = str(self.q.value("pressure_advance_preset", "") or "")
        self.pressure_advance_preset = saved if saved in ("klipper_direct", "klipper_bowden",
                                                         "marlin_direct", "marlin_bowden",
                                                         "rrf") else ""
        try:
            self.pressure_advance_start = float(self.q.value("pressure_advance_start", 0.0))
        except (TypeError, ValueError):
            self.pressure_advance_start = 0.0
        self.pressure_advance_start = max(0.0, min(5.0, self.pressure_advance_start))
        try:
            self.pressure_advance_end = float(self.q.value("pressure_advance_end", 0.1))
        except (TypeError, ValueError):
            self.pressure_advance_end = 0.1
        self.pressure_advance_end = max(0.0, min(5.0, self.pressure_advance_end))
        try:
            self.pressure_advance_step = float(self.q.value("pressure_advance_step", 0.005))
        except (TypeError, ValueError):
            self.pressure_advance_step = 0.005
        self.pressure_advance_step = max(0.001, min(1.0, self.pressure_advance_step))
        try:
            self.first_layer_test_size = float(self.q.value("first_layer_test_size", 30.0))
        except (TypeError, ValueError):
            self.first_layer_test_size = 30.0
        self.first_layer_test_size = max(10.0, min(60.0, self.first_layer_test_size))
        try:
            self.first_layer_test_height = float(self.q.value("first_layer_test_height", 0.3))
        except (TypeError, ValueError):
            self.first_layer_test_height = 0.3
        self.first_layer_test_height = max(0.1, min(1.0, self.first_layer_test_height))
        try:
            self.first_layer_test_margin = float(self.q.value("first_layer_test_margin", 15.0))
        except (TypeError, ValueError):
            self.first_layer_test_margin = 15.0
        self.first_layer_test_margin = max(5.0, min(50.0, self.first_layer_test_margin))
        try:
            self.flow_rate_test_start = float(self.q.value("flow_rate_test_start", 90.0))
        except (TypeError, ValueError):
            self.flow_rate_test_start = 90.0
        self.flow_rate_test_start = max(50.0, min(150.0, self.flow_rate_test_start))
        try:
            self.flow_rate_test_end = float(self.q.value("flow_rate_test_end", 110.0))
        except (TypeError, ValueError):
            self.flow_rate_test_end = 110.0
        self.flow_rate_test_end = max(50.0, min(150.0, self.flow_rate_test_end))
        try:
            self.flow_rate_test_step = float(self.q.value("flow_rate_test_step", 2.5))
        except (TypeError, ValueError):
            self.flow_rate_test_step = 2.5
        self.flow_rate_test_step = max(0.1, min(25.0, self.flow_rate_test_step))
        # an empty preset says the dialog picks one: the first preset (max_speed_test)
        saved = str(self.q.value("max_speed_test_preset", "") or "")
        self.max_speed_test_preset = saved if saved in ("standard_hotend", "high_flow") else ""
        try:
            self.max_speed_test_start = float(self.q.value("max_speed_test_start", 5.0))
        except (TypeError, ValueError):
            self.max_speed_test_start = 5.0
        self.max_speed_test_start = max(1.0, min(60.0, self.max_speed_test_start))
        try:
            self.max_speed_test_end = float(self.q.value("max_speed_test_end", 25.0))
        except (TypeError, ValueError):
            self.max_speed_test_end = 25.0
        self.max_speed_test_end = max(1.0, min(60.0, self.max_speed_test_end))
        try:
            self.max_speed_test_step = float(self.q.value("max_speed_test_step", 2.5))
        except (TypeError, ValueError):
            self.max_speed_test_step = 2.5
        self.max_speed_test_step = max(0.1, min(30.0, self.max_speed_test_step))
        # an empty preset says the dialog picks one: the first preset (retraction_test)
        saved = str(self.q.value("retraction_test_preset", "") or "")
        self.retraction_test_preset = saved if saved in ("direct_drive", "bowden") else ""
        try:
            self.retraction_test_start = float(self.q.value("retraction_test_start", 0.5))
        except (TypeError, ValueError):
            self.retraction_test_start = 0.5
        self.retraction_test_start = max(0.1, min(10.0, self.retraction_test_start))
        try:
            self.retraction_test_end = float(self.q.value("retraction_test_end", 3.0))
        except (TypeError, ValueError):
            self.retraction_test_end = 3.0
        self.retraction_test_end = max(0.1, min(10.0, self.retraction_test_end))
        try:
            self.retraction_test_step = float(self.q.value("retraction_test_step", 0.5))
        except (TypeError, ValueError):
            self.retraction_test_step = 0.5
        self.retraction_test_step = max(0.05, min(5.0, self.retraction_test_step))
        try:
            self.hinge_slit = float(self.q.value("hinge_slit", 15.0))
        except (TypeError, ValueError):
            self.hinge_slit = 15.0
        self.hinge_slit = max(5.0, min(100.0, self.hinge_slit))
        try:
            self.hinge_gap = float(self.q.value("hinge_gap", 3.0))
        except (TypeError, ValueError):
            self.hinge_gap = 3.0
        self.hinge_gap = max(1.0, min(20.0, self.hinge_gap))
        try:
            self.hinge_pitch = float(self.q.value("hinge_pitch", 2.0))
        except (TypeError, ValueError):
            self.hinge_pitch = 2.0
        self.hinge_pitch = max(0.5, min(10.0, self.hinge_pitch))
        try:
            self.hinge_margin = float(self.q.value("hinge_margin", 3.0))
        except (TypeError, ValueError):
            self.hinge_margin = 3.0
        self.hinge_margin = max(0.0, min(20.0, self.hinge_margin))
        self.hinge_vertical = self._bool("hinge_vertical", True)
        try:
            self.cabinet_width = float(self.q.value("cabinet_width", 600.0))
        except (TypeError, ValueError):
            self.cabinet_width = 600.0
        self.cabinet_width = max(1.0, min(5000.0, self.cabinet_width))
        try:
            self.cabinet_height = float(self.q.value("cabinet_height", 720.0))
        except (TypeError, ValueError):
            self.cabinet_height = 720.0
        self.cabinet_height = max(1.0, min(5000.0, self.cabinet_height))
        try:
            self.cabinet_depth = float(self.q.value("cabinet_depth", 560.0))
        except (TypeError, ValueError):
            self.cabinet_depth = 560.0
        self.cabinet_depth = max(1.0, min(5000.0, self.cabinet_depth))
        try:
            self.cabinet_t = float(self.q.value("cabinet_t", 18.0))
        except (TypeError, ValueError):
            self.cabinet_t = 18.0
        self.cabinet_t = max(cabinet.MIN_THICKNESS, min(cabinet.MAX_THICKNESS, self.cabinet_t))
        self.cabinet_back = str(self.q.value("cabinet_back", "inset") or "inset").strip().lower()
        if self.cabinet_back not in cabinet.BACK_KINDS:
            self.cabinet_back = "inset"
        try:
            self.cabinet_back_t = float(self.q.value("cabinet_back_t", 8.0))
        except (TypeError, ValueError):
            self.cabinet_back_t = 8.0
        self.cabinet_back_t = max(0.1, min(40.0, self.cabinet_back_t))
        try:
            self.cabinet_shelves = int(float(self.q.value("cabinet_shelves", 1)))
        except (TypeError, ValueError):
            self.cabinet_shelves = 1
        self.cabinet_shelves = max(0, min(cabinet.MAX_SHELVES, self.cabinet_shelves))
        self.cabinet_shelf_pins = self._bool("cabinet_shelf_pins", True)
        try:
            self.cabinet_plinth = float(self.q.value("cabinet_plinth", 0.0))
        except (TypeError, ValueError):
            self.cabinet_plinth = 0.0
        self.cabinet_plinth = max(0.0, min(cabinet.MAX_PLINTH, self.cabinet_plinth))
        self.cabinet_joint = str(self.q.value("cabinet_joint", "dowel") or "dowel").strip().lower()
        if self.cabinet_joint not in cabinet.JOINTS:
            self.cabinet_joint = "dowel"
        try:
            self.cabinet_tool_d = float(self.q.value("cabinet_tool_d", 6.0))
        except (TypeError, ValueError):
            self.cabinet_tool_d = 6.0
        self.cabinet_tool_d = max(0.5, min(50.0, self.cabinet_tool_d))
        self.cabinet_front = str(self.q.value("cabinet_front", "none") or "none").strip().lower()
        if self.cabinet_front not in cabinet.FRONT_KINDS:
            self.cabinet_front = "none"
        try:
            self.cabinet_doors = int(float(self.q.value("cabinet_doors", 0)))
        except (TypeError, ValueError):
            self.cabinet_doors = 0
        self.cabinet_doors = max(0, min(2, self.cabinet_doors))
        try:
            self.cabinet_drawers = int(float(self.q.value("cabinet_drawers", 3)))
        except (TypeError, ValueError):
            self.cabinet_drawers = 3
        self.cabinet_drawers = max(1, min(cabinet.MAX_DRAWERS, self.cabinet_drawers))
        try:
            self.cabinet_front_t = float(self.q.value("cabinet_front_t", 0.0))
        except (TypeError, ValueError):
            self.cabinet_front_t = 0.0
        self.cabinet_front_t = max(0.0, min(cabinet.MAX_THICKNESS, self.cabinet_front_t))
        try:
            self.cabinet_drawer_t = float(self.q.value("cabinet_drawer_t", 12.0))
        except (TypeError, ValueError):
            self.cabinet_drawer_t = 12.0
        self.cabinet_drawer_t = max(cabinet.MIN_THICKNESS,
                                    min(cabinet.MAX_THICKNESS, self.cabinet_drawer_t))
        self.vent_shape = str(self.q.value("vent_shape", "hex") or "hex").strip().lower()
        if self.vent_shape not in boxgen.VENT_SHAPES:
            self.vent_shape = "hex"
        try:
            self.vent_size = float(self.q.value("vent_size", 6.0))
        except (TypeError, ValueError):
            self.vent_size = 6.0
        self.vent_size = max(1.0, min(50.0, self.vent_size))
        try:
            self.vent_web = float(self.q.value("vent_web", 2.0))
        except (TypeError, ValueError):
            self.vent_web = 2.0
        self.vent_web = max(0.5, min(20.0, self.vent_web))
        try:
            self.vent_margin = float(self.q.value("vent_margin", 3.0))
        except (TypeError, ValueError):
            self.vent_margin = 3.0
        self.vent_margin = max(0.0, min(50.0, self.vent_margin))
        try:
            self.vent_seed = int(float(self.q.value("vent_seed", 1)))
        except (TypeError, ValueError):
            self.vent_seed = 1
        self.vent_seed = max(1, min(999999, self.vent_seed))
        try:
            self.vent_slot_length = float(self.q.value("vent_slot_length", 0.0))
        except (TypeError, ValueError):
            self.vent_slot_length = 0.0
        self.vent_slot_length = 0.0 if self.vent_slot_length <= 0 else min(500.0, self.vent_slot_length)
        try:
            self.vent_angle = float(self.q.value("vent_angle", 0.0))
        except (TypeError, ValueError):
            self.vent_angle = 0.0
        self.vent_angle = min(90.0, max(0.0, self.vent_angle))
        try:
            self.fit_test_first = float(self.q.value("fit_test_first", -0.2))
        except (TypeError, ValueError):
            self.fit_test_first = -0.2
        self.fit_test_first = max(-1.0, min(0.0, self.fit_test_first))
        try:
            self.fit_test_step = float(self.q.value("fit_test_step", 0.1))
        except (TypeError, ValueError):
            self.fit_test_step = 0.1
        self.fit_test_step = max(0.02, min(0.5, self.fit_test_step))
        try:
            self.fit_test_count = int(float(self.q.value("fit_test_count", 5)))
        except (TypeError, ValueError):
            self.fit_test_count = 5
        self.fit_test_count = max(2, min(10, self.fit_test_count))
        self.jigsaw_over = str(self.q.value("jigsaw_over", "rect"))
        self.jigsaw_over = self.jigsaw_over if self.jigsaw_over in ("rect", "shape") else "rect"
        try:
            self.jigsaw_width = float(self.q.value("jigsaw_width", 297.0))
        except (TypeError, ValueError):
            self.jigsaw_width = 297.0
        self.jigsaw_width = max(10.0, min(2000.0, self.jigsaw_width))
        try:
            self.jigsaw_height = float(self.q.value("jigsaw_height", 210.0))
        except (TypeError, ValueError):
            self.jigsaw_height = 210.0
        self.jigsaw_height = max(10.0, min(2000.0, self.jigsaw_height))
        try:
            self.jigsaw_rows = int(float(self.q.value("jigsaw_rows", 4)))
        except (TypeError, ValueError):
            self.jigsaw_rows = 4
        self.jigsaw_rows = max(2, min(jigsaw.MAX_LINES, self.jigsaw_rows))
        try:
            self.jigsaw_cols = int(float(self.q.value("jigsaw_cols", 6)))
        except (TypeError, ValueError):
            self.jigsaw_cols = 6
        self.jigsaw_cols = max(2, min(jigsaw.MAX_LINES, self.jigsaw_cols))
        try:
            self.jigsaw_knob = float(self.q.value("jigsaw_knob", 0.22))
        except (TypeError, ValueError):
            self.jigsaw_knob = 0.22
        self.jigsaw_knob = max(0.05, min(jigsaw.KNOB_RISE, self.jigsaw_knob))
        try:
            self.jigsaw_jitter = float(self.q.value("jigsaw_jitter", 0.15))
        except (TypeError, ValueError):
            self.jigsaw_jitter = 0.15
        self.jigsaw_jitter = max(0.0, min(0.3, self.jigsaw_jitter))
        try:
            self.jigsaw_seed = int(float(self.q.value("jigsaw_seed", 1)))
        except (TypeError, ValueError):
            self.jigsaw_seed = 1
        self.jigsaw_seed = max(1, min(999999, self.jigsaw_seed))
        self.puzzle_kind = str(self.q.value("puzzle_kind", "tangram"))
        self.puzzle_kind = self.puzzle_kind if self.puzzle_kind in puzzles.KINDS else "tangram"
        try:
            self.puzzle_size = float(self.q.value("puzzle_size", 120.0))
        except (TypeError, ValueError):
            self.puzzle_size = 120.0
        self.puzzle_size = max(puzzles.SIZE_MIN, min(puzzles.SIZE_MAX, self.puzzle_size))
        try:
            self.puzzle_unit = float(self.q.value("puzzle_unit", 20.0))
        except (TypeError, ValueError):
            self.puzzle_unit = 20.0
        self.puzzle_unit = max(puzzles.UNIT_MIN, min(puzzles.UNIT_MAX, self.puzzle_unit))
        self.puzzle_tray = str(self.q.value("puzzle_tray", "6x10"))
        self.puzzle_tray = self.puzzle_tray if self.puzzle_tray in puzzles.TRAY_KEYS else "6x10"
        self.puzzle_name = str(self.q.value("puzzle_name", "EMMA"))
        try:
            self.puzzle_height = float(self.q.value("puzzle_height", 60.0))
        except (TypeError, ValueError):
            self.puzzle_height = 60.0
        self.puzzle_height = max(10.0, min(300.0, self.puzzle_height))
        self.puzzle_family = str(self.q.value("puzzle_family", ""))
        try:
            self.puzzle_fit = float(self.q.value("puzzle_fit", puzzles.FIT))
        except (TypeError, ValueError):
            self.puzzle_fit = puzzles.FIT
        self.puzzle_fit = max(0.0, min(1.0, self.puzzle_fit))
        self.puzzle_tray_on = self._bool("puzzle_tray_on", True)
        self.foldbox_kind = str(self.q.value("foldbox_kind", "box"))
        self.foldbox_kind = self.foldbox_kind if self.foldbox_kind in ("box", "card") else "box"
        try:
            self.foldbox_length = float(self.q.value("foldbox_length", 100.0))
        except (TypeError, ValueError):
            self.foldbox_length = 100.0
        self.foldbox_length = max(10.0, min(1000.0, self.foldbox_length))
        try:
            self.foldbox_width = float(self.q.value("foldbox_width", 50.0))
        except (TypeError, ValueError):
            self.foldbox_width = 50.0
        self.foldbox_width = max(10.0, min(1000.0, self.foldbox_width))
        try:
            self.foldbox_height = float(self.q.value("foldbox_height", 150.0))
        except (TypeError, ValueError):
            self.foldbox_height = 150.0
        self.foldbox_height = max(10.0, min(1000.0, self.foldbox_height))
        try:
            self.foldbox_thick = float(self.q.value("foldbox_thick", 0.4))
        except (TypeError, ValueError):
            self.foldbox_thick = 0.4
        self.foldbox_thick = max(0.0, min(fold_box.THICKNESS_MAX, self.foldbox_thick))
        try:
            self.foldbox_glue = float(self.q.value("foldbox_glue", fold_box.GLUE_DEFAULT))
        except (TypeError, ValueError):
            self.foldbox_glue = fold_box.GLUE_DEFAULT
        self.foldbox_glue = max(fold_box.GLUE_MIN, min(60.0, self.foldbox_glue))
        self.foldbox_dust = self._bool("foldbox_dust", True)
        try:
            self.foldbox_card_w = float(self.q.value("foldbox_card_w", 150.0))
        except (TypeError, ValueError):
            self.foldbox_card_w = 150.0
        self.foldbox_card_w = max(10.0, min(1000.0, self.foldbox_card_w))
        try:
            self.foldbox_card_h = float(self.q.value("foldbox_card_h", 100.0))
        except (TypeError, ValueError):
            self.foldbox_card_h = 100.0
        self.foldbox_card_h = max(10.0, min(1000.0, self.foldbox_card_h))
        self.foldbox_folds = str(self.q.value("foldbox_folds", "half"))
        self.foldbox_folds = self.foldbox_folds if self.foldbox_folds in fold_box.FOLDS else "half"
        self.foldbox_orientation = str(self.q.value("foldbox_orientation", "landscape"))
        self.foldbox_orientation = (self.foldbox_orientation
                                    if self.foldbox_orientation in fold_box.ORIENTATIONS
                                    else "landscape")
        self.foldbox_lines = str(self.q.value("foldbox_lines", "score"))
        self.foldbox_lines = self.foldbox_lines if self.foldbox_lines in ("score", "perf") \
            else "score"
        try:
            self.foldbox_dash = float(self.q.value("foldbox_dash", 3.0))
        except (TypeError, ValueError):
            self.foldbox_dash = 3.0
        self.foldbox_dash = max(0.5, min(20.0, self.foldbox_dash))
        try:
            self.foldbox_gap = float(self.q.value("foldbox_gap", 1.0))
        except (TypeError, ValueError):
            self.foldbox_gap = 1.0
        self.foldbox_gap = max(0.0, min(10.0, self.foldbox_gap))
        try:
            self.polybox_sides = int(float(self.q.value("polybox_sides", 6)))
        except (TypeError, ValueError):
            self.polybox_sides = 6
        self.polybox_sides = max(polygon_box.SIDES_MIN,
                                 min(polygon_box.SIDES_MAX, self.polybox_sides))
        try:
            self.polybox_diameter = float(self.q.value("polybox_diameter", 120.0))
        except (TypeError, ValueError):
            self.polybox_diameter = 120.0
        self.polybox_diameter = max(polygon_box.DIAMETER_MIN, min(1000.0, self.polybox_diameter))
        try:
            self.polybox_height = float(self.q.value("polybox_height", 60.0))
        except (TypeError, ValueError):
            self.polybox_height = 60.0
        self.polybox_height = max(polygon_box.HEIGHT_MIN, min(500.0, self.polybox_height))
        try:
            self.polybox_thick = float(self.q.value("polybox_thick", 3.0))
        except (TypeError, ValueError):
            self.polybox_thick = 3.0
        self.polybox_thick = max(polygon_box.THICKNESS_MIN,
                                 min(polygon_box.THICKNESS_MAX, self.polybox_thick))
        self.polybox_lid = self._bool("polybox_lid", True)
        self.topo_file = str(self.q.value("topo_file", "") or "")
        try:
            self.topo_layers = int(float(self.q.value("topo_layers", 8)))
        except (TypeError, ValueError):
            self.topo_layers = 8
        self.spiro_kind = str(self.q.value("spiro_kind", "hypo"))
        self.spiro_kind = self.spiro_kind if self.spiro_kind in ("hypo", "epi", "guilloche") \
            else "hypo"
        try:
            self.spiro_fixed = int(float(self.q.value("spiro_fixed", 96)))
        except (TypeError, ValueError):
            self.spiro_fixed = 96
        self.spiro_fixed = max(spiro.FIXED_TEETH_MIN, min(spiro.FIXED_TEETH_MAX,
                                                          self.spiro_fixed))
        try:
            self.spiro_rolling = int(float(self.q.value("spiro_rolling", 36)))
        except (TypeError, ValueError):
            self.spiro_rolling = 36
        self.spiro_rolling = max(spiro.ROLL_TEETH_MIN, min(spiro.ROLL_TEETH_MAX,
                                                           self.spiro_rolling))
        try:
            self.spiro_pen = float(self.q.value("spiro_pen", 60.0))
        except (TypeError, ValueError):
            self.spiro_pen = 60.0
        self.spiro_pen = max(0.0, min(200.0, self.spiro_pen))
        self.sliceform_selected = self._bool("sliceform_selected", False)
        try:
            self.sliceform_nx = int(float(self.q.value("sliceform_nx", 6)))
        except (TypeError, ValueError):
            self.sliceform_nx = 6
        self.sliceform_nx = max(sliceform.MIN_SLICES,
                                min(sliceform.MAX_SLICES, self.sliceform_nx))
        try:
            self.sliceform_ny = int(float(self.q.value("sliceform_ny", 6)))
        except (TypeError, ValueError):
            self.sliceform_ny = 6
        self.sliceform_ny = max(sliceform.MIN_SLICES,
                                min(sliceform.MAX_SLICES, self.sliceform_ny))
        try:
            self.sliceform_t = float(self.q.value("sliceform_t", 3.0))
        except (TypeError, ValueError):
            self.sliceform_t = 3.0
        self.sliceform_t = max(0.5, min(20.0, self.sliceform_t))
        try:
            self.sliceform_clearance = float(self.q.value("sliceform_clearance", 0.1))
        except (TypeError, ValueError):
            self.sliceform_clearance = 0.1
        self.sliceform_clearance = max(0.0, min(1.0, self.sliceform_clearance))
        self.sliceform_numbers = self._bool("sliceform_numbers", True)
        # the egg-crate insert for a drawer (volura.egg_crate): the inside of the drawer,
        # the compartments, the sizes you typed and the sheet it is cut from
        self.eggcrate_w = self._number("eggcrate_w", 300.0, egg_crate.MIN_SPAN,
                                       egg_crate.MAX_SPAN)
        self.eggcrate_d = self._number("eggcrate_d", 200.0, egg_crate.MIN_SPAN,
                                       egg_crate.MAX_SPAN)
        self.eggcrate_h = self._number("eggcrate_h", 60.0, egg_crate.MIN_HIGH,
                                       egg_crate.MAX_HIGH)
        self.eggcrate_cols = int(self._number("eggcrate_cols", 3.0, egg_crate.MIN_COUNT,
                                              egg_crate.MAX_COUNT))
        self.eggcrate_rows = int(self._number("eggcrate_rows", 2.0, egg_crate.MIN_COUNT,
                                              egg_crate.MAX_COUNT))
        self.eggcrate_col_sizes = str(self.q.value("eggcrate_col_sizes", "") or "")
        self.eggcrate_row_sizes = str(self.q.value("eggcrate_row_sizes", "") or "")
        self.eggcrate_t = self._number("eggcrate_t", 3.0, egg_crate.MIN_T, egg_crate.MAX_T)
        self.eggcrate_fit = self._number("eggcrate_fit", 0.15, 0.0, 1.0)
        self.eggcrate_clearance = self._number("eggcrate_clearance", egg_crate.CLEARANCE,
                                               0.0, 20.0)
        self.eggcrate_frame = self._bool("eggcrate_frame", False)
        self.eggcrate_notch = self._bool("eggcrate_notch", True)
        self.eggcrate_names = self._bool("eggcrate_names", False)
        # the wine rack (volura.wine_rack): the bottles that lie in it, the rack and the
        # sheet it is cut from
        self.winerack_cols = int(self._number("winerack_cols", 4.0, wine_rack.COL_MIN,
                                              wine_rack.COL_MAX))
        self.winerack_rows = int(self._number("winerack_rows", 3.0, wine_rack.ROW_MIN,
                                              wine_rack.ROW_MAX))
        self.winerack_body_d = self._number("winerack_body_d", 80.0, wine_rack.BODY_MIN,
                                            wine_rack.BODY_MAX)
        self.winerack_neck_d = self._number("winerack_neck_d", 32.0, wine_rack.NECK_MIN,
                                            wine_rack.NECK_MAX)
        self.winerack_body_len = self._number("winerack_body_len", 210.0,
                                              wine_rack.BODY_LEN_MIN, wine_rack.BODY_LEN_MAX)
        self.winerack_t = self._number("winerack_t", 6.0, wine_rack.T_MIN, wine_rack.T_MAX)
        self.winerack_fit = self._number("winerack_fit", 0.1, 0.0, 1.0)
        self.winerack_top = self._bool("winerack_top", False)
        self.winerack_wall = self._bool("winerack_wall", False)
        # the spice rack (volura.spice_rack): the jars that stand in it, the rack and the
        # sheet it is cut from
        self.spicerack_cols = int(self._number("spicerack_cols", 5.0, spice_rack.COL_MIN,
                                               spice_rack.COL_MAX))
        self.spicerack_rows = int(self._number("spicerack_rows", 3.0, spice_rack.ROW_MIN,
                                               spice_rack.ROW_MAX))
        self.spicerack_jar_d = self._number("spicerack_jar_d", 50.0, spice_rack.JAR_D_MIN,
                                            spice_rack.JAR_D_MAX)
        self.spicerack_jar_h = self._number("spicerack_jar_h", 100.0, spice_rack.JAR_H_MIN,
                                            spice_rack.JAR_H_MAX)
        self.spicerack_t = self._number("spicerack_t", 6.0, spice_rack.T_MIN, spice_rack.T_MAX)
        self.spicerack_rail = self._number("spicerack_rail", 25.0, spice_rack.RAIL_MIN,
                                           0.5 * spice_rack.JAR_H_MAX)
        self.spicerack_style = str(self.q.value("spicerack_style", "straight") or "straight")
        if self.spicerack_style not in spice_rack.STYLES:
            self.spicerack_style = "straight"
        self.spicerack_wall = self._bool("spicerack_wall", False)
        # the trebuchet (volura.trebuchet): the arm, where it turns, the base and the
        # sheet it is cut from
        self.trebuchet_arm = self._number("trebuchet_arm", trebuchet.ARM_DEFAULT,
                                          trebuchet.ARM_MIN, trebuchet.ARM_MAX)
        self.trebuchet_ratio = self._number("trebuchet_ratio", trebuchet.RATIO_DEFAULT,
                                            trebuchet.RATIO_MIN, trebuchet.RATIO_MAX)
        self.trebuchet_width = self._number("trebuchet_width", trebuchet.WIDTH_DEFAULT,
                                            trebuchet.WIDTH_MIN, trebuchet.WIDTH_MAX)
        self.trebuchet_t = self._number("trebuchet_t", trebuchet.T_DEFAULT,
                                        trebuchet.T_MIN, trebuchet.T_MAX)
        self.trebuchet_axle = self._number("trebuchet_axle", trebuchet.AXLE_DEFAULT,
                                           trebuchet.AXLE_MIN, trebuchet.AXLE_MAX)
        self.trebuchet_fit = self._number("trebuchet_fit", trebuchet.FIT_DEFAULT,
                                          trebuchet.FIT_MIN, trebuchet.FIT_MAX)
        # the sundial (volura.sundial): the latitude, the longitude correction, the
        # plate and the hours it shows
        self.sundial_latitude = self._number("sundial_latitude", sundial.LATITUDE_DEFAULT,
                                             -sundial.LAT_MAX, sundial.LAT_MAX)
        self.sundial_longitude = self._number("sundial_longitude", sundial.LON_OFFSET_DEFAULT,
                                              sundial.LON_MIN, sundial.LON_MAX)
        self.sundial_shape = str(self.q.value("sundial_shape", "round") or "round")
        if self.sundial_shape not in sundial.SHAPES:
            self.sundial_shape = "round"
        self.sundial_size = self._number("sundial_size", sundial.SIZE_DEFAULT,
                                         sundial.SIZE_MIN, sundial.SIZE_MAX)
        self.sundial_t = self._number("sundial_t", sundial.T_DEFAULT,
                                      sundial.T_MIN, sundial.T_MAX)
        self.sundial_first = int(self._number("sundial_first", sundial.FIRST_DEFAULT,
                                              sundial.HOUR_MIN, sundial.HOUR_MAX))
        self.sundial_last = int(self._number("sundial_last", sundial.LAST_DEFAULT,
                                             sundial.HOUR_MIN, sundial.HOUR_MAX))
        self.sundial_roman = self._bool("sundial_roman", False)
        # the dollhouse furniture (volura.doll_furniture): the piece, the scale of the
        # dollhouse, the sheet it is cut from and the room on a slot
        self.dollfurniture_kind = str(self.q.value("dollfurniture_kind", "table") or "table")
        if self.dollfurniture_kind not in doll_furniture.KINDS:
            self.dollfurniture_kind = "table"
        try:
            self.dollfurniture_scale = int(float(self.q.value("dollfurniture_scale", 12)))
        except (TypeError, ValueError):
            self.dollfurniture_scale = 12
        if self.dollfurniture_scale not in doll_furniture.SCALES:
            self.dollfurniture_scale = 12
        self.dollfurniture_t = self._number("dollfurniture_t", 2.0, doll_furniture.T_MIN,
                                            doll_furniture.T_MAX)
        self.dollfurniture_fit = self._number("dollfurniture_fit", 0.1, doll_furniture.FIT_MIN,
                                              doll_furniture.FIT_MAX)
        # the dice tower (volura.dice_tower): the tower, the baffles that tumble the dice
        # down and the tray that catches them
        self.dicetower_w = self._number("dicetower_w", 70.0, dice_tower.W_MIN, dice_tower.W_MAX)
        self.dicetower_d = self._number("dicetower_d", 70.0, dice_tower.D_MIN, dice_tower.D_MAX)
        self.dicetower_h = self._number("dicetower_h", 220.0, dice_tower.H_MIN, dice_tower.H_MAX)
        self.dicetower_t = self._number("dicetower_t", 3.0, dice_tower.T_MIN, dice_tower.T_MAX)
        self.dicetower_baffles = int(self._number("dicetower_baffles", 3.0, dice_tower.BAF_MIN,
                                                  dice_tower.BAF_MAX))
        self.dicetower_angle = self._number("dicetower_angle", 30.0, dice_tower.ANG_MIN,
                                            dice_tower.ANG_MAX)
        self.dicetower_exit_h = self._number("dicetower_exit_h", 40.0, dice_tower.EXIT_MIN,
                                             dice_tower.H_MAX / 3.0)
        self.dicetower_tray = self._bool("dicetower_tray", True)
        self.dicetower_tray_d = self._number("dicetower_tray_d", 90.0, dice_tower.TRAY_MIN,
                                             dice_tower.TRAY_MAX)
        self.dicetower_rim = self._number("dicetower_rim", 15.0, dice_tower.RIM_MIN,
                                          dice_tower.RIM_MAX)
        # the automaton (volura.automaton): the open frame, the crankshaft, the cams and
        # the kind of every one
        self.automaton_w = self._number("automaton_w", automaton.WIDTH_DEFAULT,
                                        automaton.SIZE_MIN, automaton.SIZE_MAX)
        self.automaton_d = self._number("automaton_d", automaton.DEPTH_DEFAULT,
                                        automaton.SIZE_MIN, automaton.SIZE_MAX)
        self.automaton_h = self._number("automaton_h", automaton.HEIGHT_DEFAULT,
                                        automaton.SIZE_MIN, automaton.SIZE_MAX)
        self.automaton_t = self._number("automaton_t", automaton.T_DEFAULT, automaton.T_MIN,
                                        automaton.T_MAX)
        self.automaton_shaft = self._number("automaton_shaft", automaton.SHAFT_DEFAULT,
                                            automaton.SHAFT_MIN, automaton.SHAFT_MAX)
        self.automaton_cams = int(self._number("automaton_cams", automaton.CAMS_DEFAULT,
                                               automaton.CAMS_MIN, automaton.CAMS_MAX))
        self.automaton_kinds = str(self.q.value("automaton_kinds", "") or "")
        self.automaton_cam = self._number("automaton_cam", automaton.CAM_DEFAULT,
                                          automaton.CAM_MIN, automaton.CAM_MAX)
        self.automaton_lift = self._number("automaton_lift", automaton.LIFT_DEFAULT,
                                           automaton.LIFT_MIN, automaton.LIFT_MAX)
        # the truss bridge (volura.truss_bridge): the span, the truss and the sheet it is
        # cut from
        self.trussbridge_kind = str(self.q.value("trussbridge_kind", "warren") or "warren")
        if self.trussbridge_kind not in truss_bridge.KINDS:
            self.trussbridge_kind = "warren"
        self.trussbridge_span = self._number("trussbridge_span", 300.0, truss_bridge.SPAN_MIN,
                                             truss_bridge.SPAN_MAX)
        self.trussbridge_height = self._number("trussbridge_height", 60.0,
                                               truss_bridge.HEIGHT_MIN,
                                               0.5 * truss_bridge.SPAN_MAX)
        self.trussbridge_bays = int(self._number("trussbridge_bays", 6.0, truss_bridge.BAYS_MIN,
                                                 truss_bridge.BAYS_MAX))
        self.trussbridge_member = self._number("trussbridge_member", 6.0,
                                               truss_bridge.MEMBER_MIN, truss_bridge.MEMBER_MAX)
        self.trussbridge_width = self._number("trussbridge_width", 80.0, truss_bridge.WIDTH_MIN,
                                              truss_bridge.WIDTH_MAX)
        self.trussbridge_t = self._number("trussbridge_t", 3.0, truss_bridge.T_MIN,
                                          truss_bridge.T_MAX)
        # the xylophone (volura.xylophone): the lowest note and the number of bars, the
        # scale and the material, the measured speed of sound and the sheet it is cut from
        self.xylophone_low = str(self.q.value("xylophone_low", "C5") or "C5")
        try:
            xylophone.note_freq(self.xylophone_low)
        except ValueError:
            self.xylophone_low = "C5"
        self.xylophone_count = int(self._number("xylophone_count", 8.0, xylophone.COUNT_MIN,
                                                xylophone.COUNT_MAX))
        self.xylophone_scale = str(self.q.value("xylophone_scale", "major") or "major")
        if self.xylophone_scale not in xylophone.SCALES:
            self.xylophone_scale = "major"
        self.xylophone_material = str(self.q.value("xylophone_material", "birch plywood")
                                      or "birch plywood")
        if self.xylophone_material not in xylophone.MATERIALS:
            self.xylophone_material = "birch plywood"
        self.xylophone_speed = self._number("xylophone_speed", 0.0, 0.0, xylophone.SPEED_MAX)
        self.xylophone_t = self._number("xylophone_t", 6.0, xylophone.T_MIN, xylophone.T_MAX)
        self.xylophone_width = self._number("xylophone_width", 30.0, xylophone.WIDTH_MIN,
                                            xylophone.WIDTH_MAX)
        try:
            self.spiro_copies = int(float(self.q.value("spiro_copies", 1)))
        except (TypeError, ValueError):
            self.spiro_copies = 1
        self.spiro_copies = max(1, min(spiro.COPIES_MAX, self.spiro_copies))
        try:
            self.spiro_waves = int(float(self.q.value("spiro_waves", 24)))
        except (TypeError, ValueError):
            self.spiro_waves = 24
        self.spiro_waves = max(3, min(spiro.WAVES_MAX, self.spiro_waves))
        try:
            self.spiro_amplitude = float(self.q.value("spiro_amplitude", 3.0))
        except (TypeError, ValueError):
            self.spiro_amplitude = 3.0
        self.spiro_amplitude = max(0.2, min(20.0, self.spiro_amplitude))
        try:
            self.spiro_rings = int(float(self.q.value("spiro_rings", 8)))
        except (TypeError, ValueError):
            self.spiro_rings = 8
        self.spiro_rings = max(1, min(spiro.RINGS_MAX, self.spiro_rings))
        try:
            self.spiro_spacing = float(self.q.value("spiro_spacing", 1.5))
        except (TypeError, ValueError):
            self.spiro_spacing = 1.5
        self.spiro_spacing = max(0.2, min(10.0, self.spiro_spacing))
        try:
            self.spiro_phase = float(self.q.value("spiro_phase", 0.5))
        except (TypeError, ValueError):
            self.spiro_phase = 0.5
        self.spiro_phase = max(0.0, min(1.0, self.spiro_phase))
        try:
            self.spiro_diameter = float(self.q.value("spiro_diameter", 120.0))
        except (TypeError, ValueError):
            self.spiro_diameter = 120.0
        self.spiro_diameter = max(spiro.DIAMETER_MIN, min(spiro.DIAMETER_MAX,
                                                          self.spiro_diameter))
        self.topo_layers = max(topo_map.MIN_LAYERS, min(topo_map.MAX_LAYERS, self.topo_layers))
        self.kumiko_kind = str(self.q.value("kumiko_kind", "asanoha"))
        self.kumiko_kind = self.kumiko_kind if self.kumiko_kind in kumiko.KINDS else "asanoha"
        try:
            self.kumiko_w = float(self.q.value("kumiko_w", 200.0))
        except (TypeError, ValueError):
            self.kumiko_w = 200.0
        self.kumiko_w = max(kumiko.PANEL_MIN, min(kumiko.PANEL_MAX, self.kumiko_w))
        try:
            self.kumiko_h = float(self.q.value("kumiko_h", 150.0))
        except (TypeError, ValueError):
            self.kumiko_h = 150.0
        self.kumiko_h = max(kumiko.PANEL_MIN, min(kumiko.PANEL_MAX, self.kumiko_h))
        try:
            self.kumiko_cell = float(self.q.value("kumiko_cell", 25.0))
        except (TypeError, ValueError):
            self.kumiko_cell = 25.0
        self.kumiko_cell = max(kumiko.CELL_MIN, min(kumiko.CELL_MAX, self.kumiko_cell))
        try:
            self.kumiko_lath = float(self.q.value("kumiko_lath", 2.0))
        except (TypeError, ValueError):
            self.kumiko_lath = 2.0
        self.kumiko_lath = max(kumiko.LATH_MIN, min(kumiko.LATH_MAX, self.kumiko_lath))
        try:
            self.kumiko_frame = float(self.q.value("kumiko_frame", 10.0))
        except (TypeError, ValueError):
            self.kumiko_frame = 10.0
        self.kumiko_frame = max(kumiko.FRAME_MIN, min(kumiko.FRAME_MAX, self.kumiko_frame))
        self.kumiko_engrave = self._bool("kumiko_engrave", False)
        # Laser and Mill > Celtic Knot: the shape, the plait and what was chosen for the last knot
        self.celtic_shape = str(self.q.value("celtic_shape", "rect"))
        self.celtic_shape = self.celtic_shape if self.celtic_shape in ("rect", "ring") else "rect"
        self.celtic_kind = str(self.q.value("celtic_kind", "plait"))
        self.celtic_kind = self.celtic_kind if self.celtic_kind in celtic.KINDS else "plait"
        try:
            self.celtic_w = float(self.q.value("celtic_w", 120.0))
        except (TypeError, ValueError):
            self.celtic_w = 120.0
        self.celtic_w = max(celtic.KNOT_MIN, min(celtic.KNOT_MAX, self.celtic_w))
        try:
            self.celtic_h = float(self.q.value("celtic_h", 120.0))
        except (TypeError, ValueError):
            self.celtic_h = 120.0
        self.celtic_h = max(celtic.KNOT_MIN, min(celtic.KNOT_MAX, self.celtic_h))
        try:
            self.celtic_cols = int(self.q.value("celtic_cols", 6))
        except (TypeError, ValueError):
            self.celtic_cols = 6
        self.celtic_cols = max(celtic.COLS_MIN, min(celtic.COLS_MAX, self.celtic_cols))
        try:
            self.celtic_rows = int(self.q.value("celtic_rows", 6))
        except (TypeError, ValueError):
            self.celtic_rows = 6
        self.celtic_rows = max(celtic.COLS_MIN, min(celtic.COLS_MAX, self.celtic_rows))
        try:
            self.celtic_band = float(self.q.value("celtic_band", 0.0))
        except (TypeError, ValueError):
            self.celtic_band = 0.0
        self.celtic_crossings = int(self.q.value("celtic_crossings", 12))
        self.celtic_crossings = max(celtic.RING_MIN, min(celtic.RING_MAX,
                                                         self.celtic_crossings // 2 * 2))
        try:
            self.celtic_frame = float(self.q.value("celtic_frame", 6.0))
        except (TypeError, ValueError):
            self.celtic_frame = 6.0
        self.celtic_frame = max(celtic.FRAME_MIN, min(celtic.FRAME_MAX, self.celtic_frame))
        self.celtic_cut = self._bool("celtic_cut", False)
        self.celtic_slots = self._bool("celtic_slots", False)
        # Laser and Mill > Maze: the shape, the size and what was chosen for the last maze
        self.maze_kind = str(self.q.value("maze_kind", "grid"))
        if self.maze_kind not in maze.KINDS:
            self.maze_kind = "grid"
        for key, default, lo, hi in (
                ("maze_w", 200.0, maze.MAZE_MIN, maze.MAZE_MAX),
                ("maze_h", 150.0, maze.MAZE_MIN, maze.MAZE_MAX),
                ("maze_d", 200.0, maze.MAZE_MIN, maze.MAZE_MAX),
                ("maze_wall", 1.5, maze.WALL_MIN, maze.WALL_MAX),
                ("maze_frame", 3.0, maze.FRAME_MIN, maze.FRAME_MAX),
                ("maze_braid", 0.0, 0.0, 1.0)):
            try:
                setattr(self, key, max(lo, min(hi, float(self.q.value(key, default)))))
            except (TypeError, ValueError):
                setattr(self, key, default)
        for key, default, lo, hi in (
                ("maze_cols", 20, maze.CELLS_MIN, maze.CELLS_MAX),
                ("maze_rows", 15, maze.CELLS_MIN, maze.CELLS_MAX),
                ("maze_rings", 10, maze.RINGS_MIN, maze.RINGS_MAX),
                ("maze_sectors", 6, maze.SECTORS_MIN, maze.SECTORS_MAX),
                ("maze_seed", 1, 1, 999999)):
            try:
                setattr(self, key, max(lo, min(hi, int(float(self.q.value(key, default))))))
            except (TypeError, ValueError):
                setattr(self, key, default)
        self.maze_engrave = self._bool("maze_engrave", False)
        self.maze_solution = self._bool("maze_solution", True)
        # Laser and Mill > Birdhouse: the bird and the sizes of the last nesting box
        self.birdhouse_bird = str(self.q.value("birdhouse_bird", birdhouse.DEFAULT_BIRD))
        if self.birdhouse_bird not in birdhouse.BIRDS:
            self.birdhouse_bird = birdhouse.DEFAULT_BIRD
        for key, default, lo, hi in (
                ("birdhouse_t", birdhouse.DEFAULT_THICKNESS,
                 birdhouse.THICKNESS_MIN, birdhouse.THICKNESS_MAX),
                ("birdhouse_hole", 32.0, 10.0, 100.0),
                ("birdhouse_floor_w", 130.0, birdhouse.FLOOR_MIN, birdhouse.FLOOR_MAX),
                ("birdhouse_floor_d", 130.0, birdhouse.FLOOR_MIN, birdhouse.FLOOR_MAX),
                ("birdhouse_overhang", birdhouse.DEFAULT_ROOF_OVERHANG,
                 birdhouse.ROOF_OVERHANG_MIN, birdhouse.ROOF_OVERHANG_MAX),
                ("birdhouse_slope", birdhouse.DEFAULT_ROOF_SLOPE,
                 birdhouse.SLOPE_MIN, birdhouse.SLOPE_MAX)):
            try:
                setattr(self, key, max(lo, min(hi, float(self.q.value(key, default)))))
            except (TypeError, ValueError):
                setattr(self, key, default)
        self.birdhouse_drain = self._bool("birdhouse_drain", True)
        # Laser and Mill > Bird Feeder: the sizes of the last seed feeder
        for key, default, lo, hi in (
                ("feeder_w", bird_feeder.DEFAULT_W, bird_feeder.WIDTH_MIN, bird_feeder.WIDTH_MAX),
                ("feeder_d", bird_feeder.DEFAULT_D, bird_feeder.DEPTH_MIN, bird_feeder.DEPTH_MAX),
                ("feeder_h", bird_feeder.DEFAULT_H, bird_feeder.HEIGHT_MIN, bird_feeder.HEIGHT_MAX),
                ("feeder_t", bird_feeder.DEFAULT_T, bird_feeder.THICKNESS_MIN,
                 bird_feeder.THICKNESS_MAX),
                ("feeder_pitch", bird_feeder.DEFAULT_PITCH, bird_feeder.PITCH_MIN,
                 bird_feeder.PITCH_MAX),
                ("feeder_overhang", bird_feeder.DEFAULT_OVERHANG, bird_feeder.OVERHANG_MIN,
                 bird_feeder.OVERHANG_MAX),
                ("feeder_gap", bird_feeder.DEFAULT_HOPPER_GAP, bird_feeder.HOPPER_GAP_MIN,
                 bird_feeder.HOPPER_GAP_MAX),
                ("feeder_rim", bird_feeder.DEFAULT_RIM, bird_feeder.RIM_MIN, bird_feeder.RIM_MAX)):
            try:
                setattr(self, key, max(lo, min(hi, float(self.q.value(key, default)))))
            except (TypeError, ValueError):
                setattr(self, key, default)
        self.feeder_hopper = self._bool("feeder_hopper", True)
        self.feeder_marks = self._bool("feeder_marks", True)
        self.birdhouse_marks = self._bool("birdhouse_marks", True)
        # Laser and Mill > Insect Hotel: the sizes of the last bug house
        for key, default, lo, hi in (
                ("insecthotel_w", insect_hotel.DEFAULT_W, insect_hotel.WIDTH_MIN,
                 insect_hotel.WIDTH_MAX),
                ("insecthotel_h", insect_hotel.DEFAULT_H, insect_hotel.HEIGHT_MIN,
                 insect_hotel.HEIGHT_MAX),
                ("insecthotel_d", insect_hotel.DEFAULT_D, insect_hotel.DEPTH_MIN,
                 insect_hotel.DEPTH_MAX),
                ("insecthotel_t", insect_hotel.DEFAULT_T, insect_hotel.THICKNESS_MIN,
                 insect_hotel.THICKNESS_MAX),
                ("insecthotel_pitch", insect_hotel.DEFAULT_PITCH, insect_hotel.PITCH_MIN,
                 insect_hotel.PITCH_MAX),
                ("insecthotel_overhang", insect_hotel.DEFAULT_OVERHANG,
                 insect_hotel.OVERHANG_MIN, insect_hotel.OVERHANG_MAX),
                ("insecthotel_rows", insect_hotel.DEFAULT_ROWS, insect_hotel.ROWS_MIN,
                 insect_hotel.ROWS_MAX),
                ("insecthotel_cols", insect_hotel.DEFAULT_COLS, insect_hotel.COLS_MIN,
                 insect_hotel.COLS_MAX),
                ("insecthotel_bar_gap", insect_hotel.DEFAULT_BAR_GAP,
                 insect_hotel.BAR_GAP_MIN, insect_hotel.BAR_GAP_MAX),
                ("insecthotel_bee_cells", insect_hotel.DEFAULT_BEE_CELLS, 0,
                 insect_hotel.ROWS_MAX * insect_hotel.COLS_MAX)):
            try:
                if key.endswith(("_rows", "_cols", "_bee_cells")):
                    setattr(self, key, max(lo, min(hi, int(float(self.q.value(key, default))))))
                else:
                    setattr(self, key, max(lo, min(hi, float(self.q.value(key, default)))))
            except (TypeError, ValueError):
                setattr(self, key, default)
        self.insecthotel_marks = self._bool("insecthotel_marks", True)
        # Laser and Mill > Bat Box: the sizes of the last bat box
        for key, default, lo, hi in (
                ("batbox_w", bat_box.DEFAULT_W, bat_box.WIDTH_MIN, bat_box.WIDTH_MAX),
                ("batbox_h", bat_box.DEFAULT_H, bat_box.HEIGHT_MIN, bat_box.HEIGHT_MAX),
                ("batbox_gap", bat_box.DEFAULT_GAP, bat_box.GAP_MIN, bat_box.GAP_MAX),
                ("batbox_t", bat_box.DEFAULT_T, bat_box.THICKNESS_MIN, bat_box.THICKNESS_MAX),
                ("batbox_landing", bat_box.DEFAULT_LANDING, bat_box.LANDING_MIN,
                 bat_box.LANDING_MAX),
                ("batbox_vent", bat_box.DEFAULT_VENT, bat_box.VENT_MIN, bat_box.VENT_MAX),
                ("batbox_pitch", bat_box.DEFAULT_PITCH, bat_box.PITCH_MIN,
                 bat_box.PITCH_MAX)):
            try:
                setattr(self, key, max(lo, min(hi, float(self.q.value(key, default)))))
            except (TypeError, ValueError):
                setattr(self, key, default)
        self.batbox_marks = self._bool("batbox_marks", True)
        # Laser and Mill > Lantern: the pattern and the sizes of the last lantern
        self.lantern_sides = int(float(self.q.value("lantern_sides", 4)))
        if self.lantern_sides not in lantern.SIDES:
            self.lantern_sides = 4
        self.lantern_pattern = str(self.q.value("lantern_pattern", "hex"))
        if self.lantern_pattern not in lantern.PATTERNS:
            self.lantern_pattern = "hex"
        for key, default, lo, hi in (
                ("lantern_w", 80.0, lantern.W_MIN, lantern.W_MAX),
                ("lantern_h", 120.0, lantern.H_MIN, lantern.H_MAX),
                ("lantern_t", 3.0, lantern.T_MIN, lantern.T_MAX),
                ("lantern_size", 8.0, 1.0, 50.0),
                ("lantern_web", 2.5, 0.5, 20.0),
                ("lantern_margin", 10.0, 0.0, 50.0),
                ("lantern_tealight", lantern.TEALIGHT_D, 0.0, 200.0),
                ("lantern_top_hole", 0.6, 0.3, 0.9)):
            try:
                setattr(self, key, max(lo, min(hi, float(self.q.value(key, default)))))
            except (TypeError, ValueError):
                setattr(self, key, default)
        try:
            self.lantern_seed = max(1, min(999999, int(float(self.q.value("lantern_seed", 1)))))
        except (TypeError, ValueError):
            self.lantern_seed = 1
        self.lantern_word = str(self.q.value("lantern_word", "") or "")
        # Laser and Mill > Napkin Holder: the pattern and the sizes of the last holder
        self.napkin_pattern = str(self.q.value("napkin_pattern", "hex"))
        if self.napkin_pattern not in napkin_holder.PATTERNS:
            self.napkin_pattern = "hex"
        for key, default, lo, hi in (
                ("napkin_size", 165.0, napkin_holder.NAPKIN_MIN, napkin_holder.NAPKIN_MAX),
                ("napkin_stack", 50.0, napkin_holder.STACK_MIN, napkin_holder.STACK_MAX),
                ("napkin_t", 4.0, napkin_holder.T_MIN, napkin_holder.T_MAX),
                ("napkin_wall", 0.0, 0.0, napkin_holder.WALL_MAX),
                ("napkin_hole", 10.0, 1.0, 50.0),
                ("napkin_web", 3.0, 0.5, 20.0),
                ("napkin_fit", napkin_holder.FIT_DEFAULT, napkin_holder.FIT_MIN,
                 napkin_holder.FIT_MAX)):
            try:
                setattr(self, key, max(lo, min(hi, float(self.q.value(key, default)))))
            except (TypeError, ValueError):
                setattr(self, key, default)
        try:
            self.napkin_seed = max(1, min(999999, int(float(self.q.value("napkin_seed", 1)))))
        except (TypeError, ValueError):
            self.napkin_seed = 1
        self.napkin_word = str(self.q.value("napkin_word", "") or "")
        # Laser and Mill > Tissue Box Cover: the pattern and the sizes of the last cover
        self.tissuebox_pattern = str(self.q.value("tissuebox_pattern", "hex"))
        if self.tissuebox_pattern not in tissue_box.PATTERNS:
            self.tissuebox_pattern = "hex"
        for key, default, lo, hi in (
                ("tissuebox_w", 240.0, tissue_box.BOX_MIN, tissue_box.BOX_MAX),
                ("tissuebox_d", 120.0, tissue_box.BOX_MIN, tissue_box.BOX_MAX),
                ("tissuebox_h", 90.0, tissue_box.HEIGHT_MIN, tissue_box.HEIGHT_MAX),
                ("tissuebox_play", 3.0, tissue_box.PLAY_MIN, tissue_box.PLAY_MAX),
                ("tissuebox_t", 3.0, tissue_box.T_MIN, tissue_box.T_MAX),
                ("tissuebox_slot_w", 30.0, tissue_box.SLOT_W_MIN, 200.0),
                ("tissuebox_slot_l", 0.0, 0.0, 400.0),
                ("tissuebox_size", 12.0, tissue_box.SIZE_MIN, tissue_box.SIZE_MAX),
                ("tissuebox_web", 3.0, 0.5, 20.0)):
            try:
                setattr(self, key, max(lo, min(hi, float(self.q.value(key, default)))))
            except (TypeError, ValueError):
                setattr(self, key, default)
        self.tissuebox_round = self._bool("tissuebox_round", False)
        self.tissuebox_word = str(self.q.value("tissuebox_word", "") or "")
        self.tissuebox_notch = self._bool("tissuebox_notch", True)
        # Laser and Mill > Pinhole Camera: the paper, the optics and the sheet of the last
        # camera; a focal length of 0 takes the automatic one
        self.pinhole_paper = str(self.q.value("pinhole_paper", "9 × 13 cm"))
        if self.pinhole_paper not in pinhole_camera.FORMATS and self.pinhole_paper != "custom":
            self.pinhole_paper = "9 × 13 cm"
        for key, default, lo, hi in (
                ("pinhole_w", 100.0, pinhole_camera.PAPER_MIN, pinhole_camera.PAPER_MAX),
                ("pinhole_h", 150.0, pinhole_camera.PAPER_MIN, pinhole_camera.PAPER_MAX),
                ("pinhole_focal", 0.0, 0.0, pinhole_camera.FOCAL_MAX),
                ("pinhole_t", 3.0, pinhole_camera.T_MIN, pinhole_camera.T_MAX),
                ("pinhole_fit", 0.1, pinhole_camera.FIT_MIN, pinhole_camera.FIT_MAX)):
            try:
                setattr(self, key, max(lo, min(hi, float(self.q.value(key, default)))))
            except (TypeError, ValueError):
                setattr(self, key, default)
        self.pinhole_tripod = self._bool("pinhole_tripod", True)
        # Laser and Mill > Periscope: the mirrors, the tube and the sheet of the last
        # periscope
        for key, default, lo, hi in (
                ("periscope_mirror_w", 50.0, periscope.MIRROR_MIN, periscope.MIRROR_MAX),
                ("periscope_mirror_h", 70.0, periscope.MIRROR_MIN, periscope.MIRROR_MAX),
                ("periscope_mirror_t", 2.0, periscope.MIRROR_T_MIN, periscope.MIRROR_T_MAX),
                ("periscope_length", 400.0, periscope.LENGTH_MIN, periscope.LENGTH_MAX),
                ("periscope_t", 3.0, periscope.T_MIN, periscope.T_MAX),
                ("periscope_fit", 0.2, periscope.FIT_MIN, periscope.FIT_MAX)):
            try:
                setattr(self, key, max(lo, min(hi, float(self.q.value(key, default)))))
            except (TypeError, ValueError):
                setattr(self, key, default)
        self.periscope_mirrors = self._bool("periscope_mirrors", False)
        try:
            self.topo_width = float(self.q.value("topo_width", 200.0))
        except (TypeError, ValueError):
            self.topo_width = 200.0
        self.topo_width = max(20.0, min(1000.0, self.topo_width))
        try:
            self.topo_smooth = float(self.q.value("topo_smooth", 1.0))
        except (TypeError, ValueError):
            self.topo_smooth = 1.0
        self.topo_smooth = max(0.0, min(5.0, self.topo_smooth))
        try:
            self.topo_min_area = float(self.q.value("topo_min_area", 4.0))
        except (TypeError, ValueError):
            self.topo_min_area = 4.0
        self.topo_min_area = max(0.0, min(100.0, self.topo_min_area))
        try:
            self.topo_hole = float(self.q.value("topo_hole", 3.0))
        except (TypeError, ValueError):
            self.topo_hole = 3.0
        self.topo_hole = max(0.0, min(8.0, self.topo_hole))
        self.topo_numbers = self._bool("topo_numbers", True)
        self.slicestack_selected = self._bool("slicestack_selected", False)
        try:
            self.slicestack_sheet = float(self.q.value("slicestack_sheet", 3.0))
        except (TypeError, ValueError):
            self.slicestack_sheet = 3.0
        self.slicestack_sheet = max(0.5, min(30.0, self.slicestack_sheet))
        try:
            self.slicestack_scale = float(self.q.value("slicestack_scale", 1.0))
        except (TypeError, ValueError):
            self.slicestack_scale = 1.0
        self.slicestack_scale = max(0.01, min(10.0, self.slicestack_scale))
        try:
            self.slicestack_row = int(float(self.q.value("slicestack_row", 0)))
        except (TypeError, ValueError):
            self.slicestack_row = 0
        self.slicestack_row = max(0, min(50, self.slicestack_row))
        self.slicestack_numbers = self._bool("slicestack_numbers", True)
        try:
            self.slicestack_hole = float(self.q.value("slicestack_hole", 3.0))
        except (TypeError, ValueError):
            self.slicestack_hole = 3.0
        self.slicestack_hole = max(0.0, min(10.0, self.slicestack_hole))
        self.ringbowl_shape = str(self.q.value("ringbowl_shape", "bowl"))
        self.ringbowl_shape = self.ringbowl_shape if self.ringbowl_shape in \
            ("bowl", "dish", "vase", "cylinder", "cone") else "bowl"
        try:
            self.ringbowl_diameter = float(self.q.value("ringbowl_diameter", 180.0))
        except (TypeError, ValueError):
            self.ringbowl_diameter = 180.0
        self.ringbowl_diameter = max(40.0, min(600.0, self.ringbowl_diameter))
        try:
            self.ringbowl_height = float(self.q.value("ringbowl_height", 80.0))
        except (TypeError, ValueError):
            self.ringbowl_height = 80.0
        self.ringbowl_height = max(10.0, min(400.0, self.ringbowl_height))
        try:
            self.ringbowl_t = float(self.q.value("ringbowl_t", 6.0))
        except (TypeError, ValueError):
            self.ringbowl_t = 6.0
        self.ringbowl_t = max(2.0, min(25.0, self.ringbowl_t))
        try:
            self.ringbowl_wall = float(self.q.value("ringbowl_wall", 8.0))
        except (TypeError, ValueError):
            self.ringbowl_wall = 8.0
        self.ringbowl_wall = max(3.0, min(50.0, self.ringbowl_wall))
        try:
            self.ringbowl_sand = float(self.q.value("ringbowl_sand", 1.0))
        except (TypeError, ValueError):
            self.ringbowl_sand = 1.0
        self.ringbowl_sand = max(0.0, min(10.0, self.ringbowl_sand))
        try:
            self.ringbowl_base = int(float(self.q.value("ringbowl_base", 1)))
        except (TypeError, ValueError):
            self.ringbowl_base = 1
        self.ringbowl_base = max(0, min(12, self.ringbowl_base))
        self.ringbowl_faceted = self._bool("ringbowl_faceted", False)
        try:
            self.ringbowl_sides = int(float(self.q.value("ringbowl_sides", 12)))
        except (TypeError, ValueError):
            self.ringbowl_sides = 12
        self.ringbowl_sides = max(6, min(24, self.ringbowl_sides))
        self.ringbowl_nest = self._bool("ringbowl_nest", True)
        try:
            self.ringbowl_gap = float(self.q.value("ringbowl_gap", 3.0))
        except (TypeError, ValueError):
            self.ringbowl_gap = 3.0
        self.ringbowl_gap = max(0.0, min(20.0, self.ringbowl_gap))
        self.ringbowl_label = self._bool("ringbowl_label", True)
        self.ringbowl_family = str(self.q.value("ringbowl_family", "") or "")
        self.clock_face_shape = str(self.q.value("clock_face_shape", "round"))
        self.clock_face_shape = self.clock_face_shape if self.clock_face_shape in ("round",
                                                                                    "square") \
            else "round"
        try:
            self.clock_face_size = float(self.q.value("clock_face_size", 200.0))
        except (TypeError, ValueError):
            self.clock_face_size = 200.0
        self.clock_face_size = max(60.0, min(600.0, self.clock_face_size))
        try:
            self.clock_face_radius = float(self.q.value("clock_face_radius", 10.0))
        except (TypeError, ValueError):
            self.clock_face_radius = 10.0
        self.clock_face_radius = max(0.0, min(300.0, self.clock_face_radius))
        self.clock_face_marks = str(self.q.value("clock_face_marks", "lines"))
        self.clock_face_marks = self.clock_face_marks if self.clock_face_marks in ("lines",
                                                                                   "dots",
                                                                                   "none") \
            else "lines"
        self.clock_face_minutes = self._bool("clock_face_minutes", True)
        self.clock_face_numerals = str(self.q.value("clock_face_numerals", "arabic"))
        self.clock_face_numerals = self.clock_face_numerals if self.clock_face_numerals in (
            "arabic", "roman", "none") else "arabic"
        self.clock_face_only_quarters = self._bool("clock_face_only_quarters", False)
        try:
            self.clock_face_height = float(self.q.value("clock_face_height", 0.0))
        except (TypeError, ValueError):
            self.clock_face_height = 0.0
        self.clock_face_height = max(0.0, min(200.0, self.clock_face_height))
        self.clock_face_family = str(self.q.value("clock_face_family", ""))
        self.clock_face_bold = self._bool("clock_face_bold", False)
        try:
            self.clock_face_hole = float(self.q.value("clock_face_hole", 7.5))
        except (TypeError, ValueError):
            self.clock_face_hole = 7.5
        self.clock_face_hole = max(3.0, min(12.0, self.clock_face_hole))
        self.clock_face_keyhole = self._bool("clock_face_keyhole", False)
        try:
            self.pcal_w = float(self.q.value("pcal_w", 120.0))
        except (TypeError, ValueError):
            self.pcal_w = 120.0
        self.pcal_w = max(calendar_discs.W_MIN, min(calendar_discs.W_MAX, self.pcal_w))
        try:
            self.pcal_h = float(self.q.value("pcal_h", 160.0))
        except (TypeError, ValueError):
            self.pcal_h = 160.0
        self.pcal_h = max(calendar_discs.H_MIN, min(calendar_discs.H_MAX, self.pcal_h))
        try:
            self.pcal_t = float(self.q.value("pcal_t", 3.0))
        except (TypeError, ValueError):
            self.pcal_t = 3.0
        self.pcal_t = max(calendar_discs.T_MIN, min(calendar_discs.T_MAX, self.pcal_t))
        try:
            self.pcal_pin = float(self.q.value("pcal_pin", 4.0))
        except (TypeError, ValueError):
            self.pcal_pin = 4.0
        self.pcal_pin = max(calendar_discs.PIN_MIN, min(calendar_discs.PIN_MAX, self.pcal_pin))
        try:
            self.pcal_grip = float(self.q.value("pcal_grip", 8.0))
        except (TypeError, ValueError):
            self.pcal_grip = 8.0
        self.pcal_grip = max(calendar_discs.GRIP_MIN,
                             min(calendar_discs.GRIP_MAX, self.pcal_grip))
        self.pcal_short = self._bool("pcal_short", True)
        self.pcal_ridges = self._bool("pcal_ridges", True)
        self.pcal_family = str(self.q.value("pcal_family", ""))
        self.pcal_bold = self._bool("pcal_bold", False)
        self.advent_shape = str(self.q.value("advent_shape", "house"))
        self.advent_shape = self.advent_shape if self.advent_shape in advent.SHAPES else "house"
        try:
            self.advent_w = float(self.q.value("advent_w", 300.0))
        except (TypeError, ValueError):
            self.advent_w = 300.0
        self.advent_w = max(advent.W_MIN, min(advent.W_MAX, self.advent_w))
        try:
            self.advent_h = float(self.q.value("advent_h", 400.0))
        except (TypeError, ValueError):
            self.advent_h = 400.0
        self.advent_h = max(advent.H_MIN, min(advent.H_MAX, self.advent_h))
        try:
            self.advent_border = float(self.q.value("advent_border", 12.0))
        except (TypeError, ValueError):
            self.advent_border = 12.0
        self.advent_border = max(advent.BORDER_MIN, min(advent.BORDER_MAX, self.advent_border))
        try:
            self.advent_gap = float(self.q.value("advent_gap", 6.0))
        except (TypeError, ValueError):
            self.advent_gap = 6.0
        self.advent_gap = max(advent.GAP_MIN, min(advent.GAP_MAX, self.advent_gap))
        try:
            self.advent_t = float(self.q.value("advent_t", 3.0))
        except (TypeError, ValueError):
            self.advent_t = 3.0
        self.advent_t = max(advent.T_MIN, min(advent.T_MAX, self.advent_t))
        try:
            self.advent_spacers = int(float(self.q.value("advent_spacers", 1)))
        except (TypeError, ValueError):
            self.advent_spacers = 1
        self.advent_spacers = max(advent.SPACERS_MIN,
                                  min(advent.SPACERS_MAX, self.advent_spacers))
        self.advent_shuffle = self._bool("advent_shuffle", True)
        try:
            self.advent_seed = int(float(self.q.value("advent_seed", advent.SEED)))
        except (TypeError, ValueError):
            self.advent_seed = advent.SEED
        self.advent_seed = max(1, min(999999, self.advent_seed))
        self.advent_family = str(self.q.value("advent_family", ""))
        self.advent_bold = self._bool("advent_bold", False)
        self.board_kind = str(self.q.value("board_kind", "chess"))
        self.board_kind = (self.board_kind if self.board_kind in ("chess", "draughts",
                                                                  "backgammon") else "chess")
        try:
            self.board_square = float(self.q.value("board_square", 40.0))
        except (TypeError, ValueError):
            self.board_square = 40.0
        self.board_square = max(game_board.SQUARE_MIN, min(game_board.SQUARE_MAX,
                                                           self.board_square))
        try:
            self.board_width = float(self.q.value("board_width", 500.0))
        except (TypeError, ValueError):
            self.board_width = 500.0
        self.board_width = max(50.0, min(2000.0, self.board_width))
        try:
            self.board_height = float(self.q.value("board_height", 400.0))
        except (TypeError, ValueError):
            self.board_height = 400.0
        self.board_height = max(50.0, min(2000.0, self.board_height))
        try:
            self.board_bar = float(self.q.value("board_bar", 30.0))
        except (TypeError, ValueError):
            self.board_bar = 30.0
        self.board_bar = max(0.0, min(200.0, self.board_bar))
        try:
            self.board_border = float(self.q.value("board_border", 15.0))
        except (TypeError, ValueError):
            self.board_border = 15.0
        self.board_border = max(0.0, min(200.0, self.board_border))
        try:
            self.board_radius = float(self.q.value("board_radius", 3.0))
        except (TypeError, ValueError):
            self.board_radius = 3.0
        self.board_radius = max(0.0, min(50.0, self.board_radius))
        self.board_coords = self._bool("board_coords", True)
        self.board_pieces = self._bool("board_pieces", False)
        try:
            self.board_diameter = float(self.q.value("board_diameter", 0.0))
        except (TypeError, ValueError):
            self.board_diameter = 0.0
        self.board_diameter = max(0.0, min(200.0, self.board_diameter))
        try:
            self.chesspieces_square = float(self.q.value("chesspieces_square", 40.0))
        except (TypeError, ValueError):
            self.chesspieces_square = 40.0
        self.chesspieces_square = max(game_board.SQUARE_MIN, min(game_board.SQUARE_MAX,
                                                                 self.chesspieces_square))
        try:
            self.chesspieces_t = float(self.q.value("chesspieces_t", 3.0))
        except (TypeError, ValueError):
            self.chesspieces_t = 3.0
        self.chesspieces_t = max(chess_pieces.T_MIN, min(chess_pieces.T_MAX,
                                                         self.chesspieces_t))
        try:
            self.chesspieces_fit = float(self.q.value("chesspieces_fit", 0.1))
        except (TypeError, ValueError):
            self.chesspieces_fit = 0.1
        self.chesspieces_fit = max(chess_pieces.FIT_MIN, min(chess_pieces.FIT_MAX,
                                                             self.chesspieces_fit))
        self.chesspieces_colours = str(self.q.value("chesspieces_colours", "both"))
        self.chesspieces_colours = (self.chesspieces_colours
                                    if self.chesspieces_colours in chess_pieces.COLOURS
                                    else "both")
        self.chesspieces_marks = self._bool("chesspieces_marks", True)
        self.chesspieces_kinds = [k for k in str(self.q.value(
            "chesspieces_kinds", "pawn,rook,knight,bishop,queen,king") or "").split(",")
            if k in chess_pieces.KINDS]
        if not self.chesspieces_kinds:
            self.chesspieces_kinds = list(chess_pieces.KINDS)
        self.material_test_kind = str(self.q.value("material_test_kind", "engrave"))
        self.material_test_kind = (self.material_test_kind
                                   if self.material_test_kind in ("engrave", "cut") else "engrave")
        try:
            self.material_test_power_from = float(self.q.value("material_test_power_from", 10.0))
        except (TypeError, ValueError):
            self.material_test_power_from = 10.0
        self.material_test_power_from = max(0.0, min(100.0, self.material_test_power_from))
        try:
            self.material_test_power_to = float(self.q.value("material_test_power_to", 100.0))
        except (TypeError, ValueError):
            self.material_test_power_to = 100.0
        self.material_test_power_to = max(0.0, min(100.0, self.material_test_power_to))
        try:
            self.material_test_speed_from = float(self.q.value("material_test_speed_from", 5.0))
        except (TypeError, ValueError):
            self.material_test_speed_from = 5.0
        self.material_test_speed_from = max(0.1, min(1000.0, self.material_test_speed_from))
        try:
            self.material_test_speed_to = float(self.q.value("material_test_speed_to", 50.0))
        except (TypeError, ValueError):
            self.material_test_speed_to = 50.0
        self.material_test_speed_to = max(0.1, min(1000.0, self.material_test_speed_to))
        try:
            self.material_test_cols = int(float(self.q.value("material_test_cols", 5)))
        except (TypeError, ValueError):
            self.material_test_cols = 5
        self.material_test_cols = max(2, min(material_test.MAX_CELLS, self.material_test_cols))
        try:
            self.material_test_rows = int(float(self.q.value("material_test_rows", 5)))
        except (TypeError, ValueError):
            self.material_test_rows = 5
        self.material_test_rows = max(2, min(material_test.MAX_CELLS, self.material_test_rows))
        try:
            self.material_test_cell = float(self.q.value("material_test_cell", 10.0))
        except (TypeError, ValueError):
            self.material_test_cell = 10.0
        self.material_test_cell = max(material_test.MIN_CELL, min(200.0, self.material_test_cell))
        try:
            self.material_test_gap = float(self.q.value("material_test_gap", 3.0))
        except (TypeError, ValueError):
            self.material_test_gap = 3.0
        self.material_test_gap = max(0.0, min(50.0, self.material_test_gap))
        try:
            self.material_test_passes = int(float(self.q.value("material_test_passes", 1)))
        except (TypeError, ValueError):
            self.material_test_passes = 1
        self.material_test_passes = max(1, min(10, self.material_test_passes))
        self.name_list_names = str(self.q.value("name_list_names", "") or "")[:20000]
        self.name_list_kind = str(self.q.value("name_list_kind", "rounded"))
        self.name_list_kind = self.name_list_kind if self.name_list_kind in ("rounded", "ellipse",
                                                                             "shape") else "rounded"
        self.ornament_kind = str(self.q.value("ornament_kind", "star"))
        self.ornament_kind = self.ornament_kind if self.ornament_kind in ornament.KINDS \
            else "star"
        try:
            self.ornament_size = float(self.q.value("ornament_size", 80.0))
        except (TypeError, ValueError):
            self.ornament_size = 80.0
        self.ornament_size = max(30.0, min(400.0, self.ornament_size))
        self.ornament_names = str(self.q.value("ornament_names", "") or "")[:20000]
        try:
            self.ornament_hole = float(self.q.value("ornament_hole", 4.0))
        except (TypeError, ValueError):
            self.ornament_hole = 4.0
        self.ornament_hole = max(2.0, min(10.0, self.ornament_hole))
        self.ornament_style = str(self.q.value("ornament_style", "none"))
        self.ornament_style = self.ornament_style if self.ornament_style in ("none", "dots",
                                                                             "stars",
                                                                             "snowflake") \
            else "none"
        self.ornament_family = str(self.q.value("ornament_family", "") or "")
        self.ornament_bold = self._bool("ornament_bold", False)
        # Laser and Mill > Mobile: the levels, the layout and the shapes of the last mobile
        try:
            self.mobile_levels = int(float(self.q.value("mobile_levels", 3)))
        except (TypeError, ValueError):
            self.mobile_levels = 3
        self.mobile_levels = max(mobile.LEVELS_MIN, min(mobile.LEVELS_MAX, self.mobile_levels))
        self.mobile_layout = str(self.q.value("mobile_layout", "balanced") or "balanced")
        self.mobile_layout = self.mobile_layout if self.mobile_layout in mobile.LAYOUTS \
            else "balanced"
        self.mobile_kinds = [k for k in str(self.q.value(
            "mobile_kinds", "star,moon,cloud") or "").split(",") if k in mobile.KINDS]
        if not self.mobile_kinds:
            self.mobile_kinds = ["star", "moon", "cloud"]
        try:
            self.mobile_size = float(self.q.value("mobile_size", 60.0))
        except (TypeError, ValueError):
            self.mobile_size = 60.0
        self.mobile_size = max(mobile.SIZE_MIN, min(mobile.SIZE_MAX, self.mobile_size))
        try:
            self.marblerun_w = float(self.q.value("marblerun_w", marble_run.W_DEFAULT))
        except (TypeError, ValueError):
            self.marblerun_w = marble_run.W_DEFAULT
        self.marblerun_w = max(marble_run.W_MIN, min(marble_run.W_MAX, self.marblerun_w))
        try:
            self.marblerun_ramps = int(float(self.q.value("marblerun_ramps",
                                                          marble_run.RAMPS_DEFAULT)))
        except (TypeError, ValueError):
            self.marblerun_ramps = marble_run.RAMPS_DEFAULT
        self.marblerun_ramps = max(marble_run.RAMPS_MIN, min(marble_run.RAMPS_MAX,
                                                             self.marblerun_ramps))
        try:
            self.marblerun_marble = float(self.q.value("marblerun_marble",
                                                       marble_run.MARBLE_DEFAULT))
        except (TypeError, ValueError):
            self.marblerun_marble = marble_run.MARBLE_DEFAULT
        self.marblerun_marble = max(marble_run.MARBLE_MIN, min(marble_run.MARBLE_MAX,
                                                               self.marblerun_marble))
        try:
            self.marblerun_slope = float(self.q.value("marblerun_slope",
                                                      marble_run.SLOPE_DEFAULT))
        except (TypeError, ValueError):
            self.marblerun_slope = marble_run.SLOPE_DEFAULT
        self.marblerun_slope = max(marble_run.SLOPE_MIN, min(marble_run.SLOPE_MAX,
                                                             self.marblerun_slope))
        try:
            self.marblerun_spacing = float(self.q.value("marblerun_spacing", 0.0))
        except (TypeError, ValueError):
            self.marblerun_spacing = 0.0
        self.marblerun_spacing = max(0.0, min(marble_run.W_MAX, self.marblerun_spacing))
        try:
            self.marblerun_t = float(self.q.value("marblerun_t", marble_run.T_DEFAULT))
        except (TypeError, ValueError):
            self.marblerun_t = marble_run.T_DEFAULT
        self.marblerun_t = max(marble_run.T_MIN, min(marble_run.T_MAX, self.marblerun_t))
        try:
            self.marblerun_fit = float(self.q.value("marblerun_fit", bookend.FIT_DEFAULT))
        except (TypeError, ValueError):
            self.marblerun_fit = bookend.FIT_DEFAULT
        self.marblerun_fit = max(bookend.FIT_MIN, min(bookend.FIT_MAX, self.marblerun_fit))
        self.mobile_vary = self._bool("mobile_vary", True)
        try:
            self.mobile_seed = int(float(self.q.value("mobile_seed", 1)))
        except (TypeError, ValueError):
            self.mobile_seed = 1
        self.mobile_seed = max(0, min(999999, self.mobile_seed))
        try:
            self.mobile_span = float(self.q.value("mobile_span", 300.0))
        except (TypeError, ValueError):
            self.mobile_span = 300.0
        self.mobile_span = max(mobile.SPAN_MIN, min(mobile.SPAN_MAX, self.mobile_span))
        try:
            self.mobile_arm_w = float(self.q.value("mobile_arm_w", 8.0))
        except (TypeError, ValueError):
            self.mobile_arm_w = 8.0
        self.mobile_arm_w = max(mobile.ARM_W_MIN, min(mobile.ARM_W_MAX, self.mobile_arm_w))
        try:
            self.mobile_hole = float(self.q.value("mobile_hole", 2.5))
        except (TypeError, ValueError):
            self.mobile_hole = 2.5
        self.mobile_hole = max(1.0, min(6.0, self.mobile_hole))
        try:
            self.name_list_w = float(self.q.value("name_list_w", 60.0))
        except (TypeError, ValueError):
            self.name_list_w = 60.0
        self.name_list_w = max(10.0, min(300.0, self.name_list_w))
        try:
            self.name_list_h = float(self.q.value("name_list_h", 20.0))
        except (TypeError, ValueError):
            self.name_list_h = 20.0
        self.name_list_h = max(10.0, min(300.0, self.name_list_h))
        try:
            self.name_list_radius = float(self.q.value("name_list_radius", 3.0))
        except (TypeError, ValueError):
            self.name_list_radius = 3.0
        self.name_list_radius = max(0.0, min(150.0, self.name_list_radius))
        try:
            self.name_list_margin = float(self.q.value("name_list_margin", 3.0))
        except (TypeError, ValueError):
            self.name_list_margin = 3.0
        self.name_list_margin = max(0.0, min(50.0, self.name_list_margin))
        try:
            self.name_list_hole = float(self.q.value("name_list_hole", 0.0))
        except (TypeError, ValueError):
            self.name_list_hole = 0.0
        self.name_list_hole = max(0.0, min(10.0, self.name_list_hole))
        self.name_list_family = str(self.q.value("name_list_family", "") or "")
        self.name_list_bold = bool(self.q.value("name_list_bold", False))
        self.lsign_text = str(self.q.value("lsign_text", "Volura") or "")[:200]
        self.lsign_family = str(self.q.value("lsign_family", "") or "")
        self.lsign_bold = bool(self.q.value("lsign_bold", False))
        try:
            self.lsign_h = float(self.q.value("lsign_h", 50.0))
        except (TypeError, ValueError):
            self.lsign_h = 50.0
        self.bookend_kind = str(self.q.value("bookend_kind", "plain") or "plain")
        self.bookend_kind = self.bookend_kind if self.bookend_kind in ("plain", "text",
                                                                       "shape") else "plain"
        self.bookend_text = str(self.q.value("bookend_text", "Volura") or "")[:200]
        self.bookend_family = str(self.q.value("bookend_family", "") or "")
        try:
            self.bookend_w = float(self.q.value("bookend_w", 120.0))
        except (TypeError, ValueError):
            self.bookend_w = 120.0
        self.bookend_w = max(bookend.W_MIN, min(bookend.W_MAX, self.bookend_w))
        try:
            self.bookend_h = float(self.q.value("bookend_h", 160.0))
        except (TypeError, ValueError):
            self.bookend_h = 160.0
        self.bookend_h = max(bookend.H_MIN, min(bookend.H_MAX, self.bookend_h))
        try:
            self.bookend_t = float(self.q.value("bookend_t", bookend.T_DEFAULT))
        except (TypeError, ValueError):
            self.bookend_t = bookend.T_DEFAULT
        self.bookend_t = max(bookend.T_MIN, min(bookend.T_MAX, self.bookend_t))
        try:
            self.bookend_foot = float(self.q.value("bookend_foot", 0.0))
        except (TypeError, ValueError):
            self.bookend_foot = 0.0
        self.bookend_foot = max(0.0, min(bookend.FOOT_MAX, self.bookend_foot))
        self.bookend_brace = bool(self.q.value("bookend_brace", True))
        try:
            self.bookend_fit = float(self.q.value("bookend_fit", bookend.FIT_DEFAULT))
        except (TypeError, ValueError):
            self.bookend_fit = bookend.FIT_DEFAULT
        self.bookend_fit = max(bookend.FIT_MIN, min(bookend.FIT_MAX, self.bookend_fit))
        self.abacus_kind = str(self.q.value("abacus_kind", "soroban") or "soroban")
        self.abacus_kind = self.abacus_kind if self.abacus_kind in abacus.DECKS else "soroban"
        try:
            self.abacus_rods = int(self.q.value("abacus_rods",
                                                abacus.RODS_DEFAULT["soroban"]))
        except (TypeError, ValueError):
            self.abacus_rods = abacus.RODS_DEFAULT["soroban"]
        self.abacus_rods = max(abacus.RODS_MIN, min(abacus.RODS_MAX, self.abacus_rods))
        try:
            self.abacus_base = int(self.q.value("abacus_base", abacus.BASE_DEFAULT))
        except (TypeError, ValueError):
            self.abacus_base = abacus.BASE_DEFAULT
        self.abacus_base = max(abacus.BASE_MIN, min(abacus.BASE_MAX, self.abacus_base))
        try:
            self.abacus_beads = int(self.q.value("abacus_beads", self.abacus_base))
        except (TypeError, ValueError):
            self.abacus_beads = self.abacus_base
        self.abacus_beads = max(abacus.BEADS_MIN, min(abacus.BEADS_MAX, self.abacus_beads))
        try:
            self.abacus_t = float(self.q.value("abacus_t", abacus.T_DEFAULT))
        except (TypeError, ValueError):
            self.abacus_t = abacus.T_DEFAULT
        self.abacus_t = max(abacus.T_MIN, min(abacus.T_MAX, self.abacus_t))
        try:
            self.abacus_rod = float(self.q.value("abacus_rod", abacus.ROD_DEFAULT))
        except (TypeError, ValueError):
            self.abacus_rod = abacus.ROD_DEFAULT
        self.abacus_rod = max(abacus.ROD_MIN, min(abacus.ROD_MAX, self.abacus_rod))
        try:
            self.abacus_bead = float(self.q.value("abacus_bead", abacus.BEAD_DEFAULT))
        except (TypeError, ValueError):
            self.abacus_bead = abacus.BEAD_DEFAULT
        self.abacus_bead = max(abacus.BEAD_MIN, min(abacus.BEAD_MAX, self.abacus_bead))
        try:
            self.abacus_layers = int(self.q.value("abacus_layers", abacus.LAYERS_DEFAULT))
        except (TypeError, ValueError):
            self.abacus_layers = abacus.LAYERS_DEFAULT
        self.abacus_layers = max(abacus.LAYERS_MIN, min(abacus.LAYERS_MAX,
                                                       self.abacus_layers))
        self.keyrack_shape = str(self.q.value("keyrack_shape", "rounded") or "rounded")
        self.keyrack_shape = self.keyrack_shape if self.keyrack_shape in ("rounded",
                                                                           "house") else "rounded"
        self.keyrack_text = str(self.q.value("keyrack_text", "") or "")[:200]
        self.keyrack_family = str(self.q.value("keyrack_family", "") or "")
        try:
            self.keyrack_w = float(self.q.value("keyrack_w", 240.0))
        except (TypeError, ValueError):
            self.keyrack_w = 240.0
        self.keyrack_w = max(key_rack.W_MIN, min(key_rack.W_MAX, self.keyrack_w))
        try:
            self.keyrack_h = float(self.q.value("keyrack_h", 120.0))
        except (TypeError, ValueError):
            self.keyrack_h = 120.0
        self.keyrack_h = max(key_rack.H_MIN, min(key_rack.H_MAX, self.keyrack_h))
        try:
            self.keyrack_t = float(self.q.value("keyrack_t", key_rack.T_DEFAULT))
        except (TypeError, ValueError):
            self.keyrack_t = key_rack.T_DEFAULT
        self.keyrack_t = max(key_rack.T_MIN, min(key_rack.T_MAX, self.keyrack_t))
        try:
            self.keyrack_hooks = int(float(self.q.value("keyrack_hooks", 5)))
        except (TypeError, ValueError):
            self.keyrack_hooks = 5
        self.keyrack_hooks = max(key_rack.HOOKS_MIN, min(key_rack.HOOKS_MAX,
                                                         self.keyrack_hooks))
        try:
            self.keyrack_hook_len = float(self.q.value("keyrack_hook_len",
                                                       key_rack.HOOK_LEN_DEFAULT))
        except (TypeError, ValueError):
            self.keyrack_hook_len = key_rack.HOOK_LEN_DEFAULT
        self.keyrack_hook_len = max(key_rack.HOOK_LEN_MIN, min(key_rack.HOOK_LEN_MAX,
                                                               self.keyrack_hook_len))
        self.keyrack_shelf = bool(self.q.value("keyrack_shelf", True))
        try:
            self.keyrack_shelf_d = float(self.q.value("keyrack_shelf_d",
                                                      key_rack.SHELF_D_DEFAULT))
        except (TypeError, ValueError):
            self.keyrack_shelf_d = key_rack.SHELF_D_DEFAULT
        self.keyrack_shelf_d = max(key_rack.SHELF_D_MIN, min(key_rack.SHELF_D_MAX,
                                                             self.keyrack_shelf_d))
        try:
            self.keyrack_fit = float(self.q.value("keyrack_fit", key_rack.FIT_DEFAULT))
        except (TypeError, ValueError):
            self.keyrack_fit = key_rack.FIT_DEFAULT
        self.keyrack_fit = max(bookend.FIT_MIN, min(bookend.FIT_MAX, self.keyrack_fit))
        self.nametrain_name = str(self.q.value("nametrain_name", "Volura") or "")[:200]
        self.nametrain_family = str(self.q.value("nametrain_family", "") or "")
        self.nametrain_bold = bool(self.q.value("nametrain_bold", False))
        try:
            self.nametrain_h = float(self.q.value("nametrain_h", name_train.LETTER_H_DEFAULT))
        except (TypeError, ValueError):
            self.nametrain_h = name_train.LETTER_H_DEFAULT
        self.nametrain_h = max(name_train.LETTER_H_MIN,
                               min(name_train.LETTER_H_MAX, self.nametrain_h))
        try:
            self.nametrain_t = float(self.q.value("nametrain_t", name_train.T_DEFAULT))
        except (TypeError, ValueError):
            self.nametrain_t = name_train.T_DEFAULT
        self.nametrain_t = max(name_train.T_MIN, min(name_train.T_MAX, self.nametrain_t))
        try:
            self.nametrain_wheel = float(self.q.value("nametrain_wheel",
                                                      name_train.WHEEL_D_DEFAULT))
        except (TypeError, ValueError):
            self.nametrain_wheel = name_train.WHEEL_D_DEFAULT
        self.nametrain_wheel = max(name_train.WHEEL_D_MIN,
                                   min(name_train.WHEEL_D_MAX, self.nametrain_wheel))
        try:
            self.nametrain_axle = float(self.q.value("nametrain_axle",
                                                     name_train.AXLE_D_DEFAULT))
        except (TypeError, ValueError):
            self.nametrain_axle = name_train.AXLE_D_DEFAULT
        self.nametrain_axle = max(name_train.AXLE_D_MIN,
                                  min(name_train.AXLE_D_MAX, self.nametrain_axle))
        try:
            self.nametrain_fit = float(self.q.value("nametrain_fit",
                                                    name_train.FIT_DEFAULT))
        except (TypeError, ValueError):
            self.nametrain_fit = name_train.FIT_DEFAULT
        self.nametrain_fit = max(bookend.FIT_MIN, min(bookend.FIT_MAX, self.nametrain_fit))
        self.toycar_kind = str(self.q.value("toycar_kind", "car") or "car")
        self.toycar_kind = self.toycar_kind if self.toycar_kind in toy_car.KINDS else "car"
        try:
            self.toycar_length = float(self.q.value("toycar_length", toy_car.LENGTH_DEFAULT))
        except (TypeError, ValueError):
            self.toycar_length = toy_car.LENGTH_DEFAULT
        self.toycar_length = max(toy_car.LENGTH_MIN,
                                 min(toy_car.LENGTH_MAX, self.toycar_length))
        try:
            self.toycar_height = float(self.q.value("toycar_height", toy_car.HEIGHT_DEFAULT))
        except (TypeError, ValueError):
            self.toycar_height = toy_car.HEIGHT_DEFAULT
        self.toycar_height = max(toy_car.HEIGHT_MIN, min(200.0, self.toycar_height))
        try:
            self.toycar_layers = int(float(self.q.value("toycar_layers",
                                                        toy_car.LAYERS_DEFAULT)))
        except (TypeError, ValueError):
            self.toycar_layers = toy_car.LAYERS_DEFAULT
        self.toycar_layers = max(toy_car.LAYERS_MIN,
                                 min(toy_car.LAYERS_MAX, self.toycar_layers))
        try:
            self.toycar_t = float(self.q.value("toycar_t", toy_car.T_DEFAULT))
        except (TypeError, ValueError):
            self.toycar_t = toy_car.T_DEFAULT
        self.toycar_t = max(toy_car.T_MIN, min(toy_car.T_MAX, self.toycar_t))
        try:
            self.toycar_wheel = float(self.q.value("toycar_wheel", toy_car.WHEEL_D_DEFAULT))
        except (TypeError, ValueError):
            self.toycar_wheel = toy_car.WHEEL_D_DEFAULT
        self.toycar_wheel = max(toy_car.WHEEL_D_MIN, min(100.0, self.toycar_wheel))
        try:
            self.toycar_axle = float(self.q.value("toycar_axle", toy_car.AXLE_D_DEFAULT))
        except (TypeError, ValueError):
            self.toycar_axle = toy_car.AXLE_D_DEFAULT
        self.toycar_axle = max(toy_car.AXLE_D_MIN,
                               min(toy_car.AXLE_D_MAX, self.toycar_axle))
        self.toycar_hubs = bool(self.q.value("toycar_hubs", True))
        self.lsign_h = max(10.0, min(300.0, self.lsign_h))
        try:
            self.lsign_count = int(float(self.q.value("lsign_count", 3)))
        except (TypeError, ValueError):
            self.lsign_count = 3
        self.lsign_count = max(2, min(5, self.lsign_count))
        try:
            self.lsign_step = float(self.q.value("lsign_step", 6.0))
        except (TypeError, ValueError):
            self.lsign_step = 6.0
        self.lsign_step = max(1.0, min(30.0, self.lsign_step))
        self.lsign_backing = str(self.q.value("lsign_backing", "rounded"))
        self.lsign_backing = self.lsign_backing if self.lsign_backing in ("halo", "rounded",
                                                                         "ellipse") else "rounded"
        try:
            self.lsign_margin = float(self.q.value("lsign_margin", 8.0))
        except (TypeError, ValueError):
            self.lsign_margin = 8.0
        self.lsign_margin = max(0.0, min(100.0, self.lsign_margin))
        try:
            self.lsign_radius = float(self.q.value("lsign_radius", 6.0))
        except (TypeError, ValueError):
            self.lsign_radius = 6.0
        self.lsign_radius = max(0.0, min(150.0, self.lsign_radius))
        self.lsign_pins = bool(self.q.value("lsign_pins", True))
        try:
            self.lsign_pin_d = float(self.q.value("lsign_pin_d", 3.0))
        except (TypeError, ValueError):
            self.lsign_pin_d = 3.0
        self.lsign_pin_d = max(0.5, min(10.0, self.lsign_pin_d))
        self.pframe_photo = str(self.q.value("pframe_photo", "10x15"))
        self.pframe_photo = self.pframe_photo if self.pframe_photo in picture_frame.PHOTOS \
            else "10x15"
        try:
            self.pframe_w = float(self.q.value("pframe_w", 100.0))
        except (TypeError, ValueError):
            self.pframe_w = 100.0
        self.pframe_w = max(picture_frame.PHOTO_MIN, min(picture_frame.PHOTO_MAX,
                                                         self.pframe_w))
        try:
            self.pframe_h = float(self.q.value("pframe_h", 150.0))
        except (TypeError, ValueError):
            self.pframe_h = 150.0
        self.pframe_h = max(picture_frame.PHOTO_MIN, min(picture_frame.PHOTO_MAX,
                                                         self.pframe_h))
        self.pframe_landscape = self._bool("pframe_landscape", False)
        try:
            self.pframe_border = float(self.q.value("pframe_border", 25.0))
        except (TypeError, ValueError):
            self.pframe_border = 25.0
        self.pframe_border = max(picture_frame.BORDER_MIN,
                                 min(picture_frame.BORDER_MAX, self.pframe_border))
        self.pframe_window = str(self.q.value("pframe_window", "rect"))
        self.pframe_window = self.pframe_window if self.pframe_window in picture_frame.WINDOWS \
            else "rect"
        try:
            self.pframe_radius = float(self.q.value("pframe_radius", 6.0))
        except (TypeError, ValueError):
            self.pframe_radius = 6.0
        self.pframe_radius = max(0.0, min(150.0, self.pframe_radius))
        try:
            self.pframe_mat = float(self.q.value("pframe_mat", 0.0))
        except (TypeError, ValueError):
            self.pframe_mat = 0.0
        self.pframe_mat = max(0.0, min(picture_frame.MAT_MAX, self.pframe_mat))
        try:
            self.pframe_t = float(self.q.value("pframe_t", 3.0))
        except (TypeError, ValueError):
            self.pframe_t = 3.0
        self.pframe_t = max(picture_frame.T_MIN, min(picture_frame.T_MAX, self.pframe_t))
        try:
            self.pframe_spacers = int(float(self.q.value("pframe_spacers", 1)))
        except (TypeError, ValueError):
            self.pframe_spacers = 1
        self.pframe_spacers = max(1, min(2, self.pframe_spacers))
        self.pframe_hanger = self._bool("pframe_hanger", True)
        self.pframe_stand = self._bool("pframe_stand", True)
        self.pframe_pins = self._bool("pframe_pins", True)
        try:
            self.shadowbox_w = float(self.q.value("shadowbox_w", 180.0))
        except (TypeError, ValueError):
            self.shadowbox_w = 180.0
        self.shadowbox_w = max(shadow_box.W_MIN, min(shadow_box.W_MAX, self.shadowbox_w))
        try:
            self.shadowbox_h = float(self.q.value("shadowbox_h", 130.0))
        except (TypeError, ValueError):
            self.shadowbox_h = 130.0
        self.shadowbox_h = max(shadow_box.W_MIN, min(shadow_box.W_MAX, self.shadowbox_h))
        try:
            self.shadowbox_layers = int(float(self.q.value("shadowbox_layers", 5)))
        except (TypeError, ValueError):
            self.shadowbox_layers = 5
        self.shadowbox_layers = max(shadow_box.LAYERS_MIN,
                                    min(shadow_box.LAYERS_MAX, self.shadowbox_layers))
        self.shadowbox_scene = str(self.q.value("shadowbox_scene", "hills"))
        self.shadowbox_scene = self.shadowbox_scene if self.shadowbox_scene \
            in shadow_box.SCENES else "hills"
        try:
            self.shadowbox_seed = int(float(self.q.value("shadowbox_seed", 1)))
        except (TypeError, ValueError):
            self.shadowbox_seed = 1
        self.shadowbox_seed = max(1, min(99999, self.shadowbox_seed))
        try:
            self.shadowbox_t = float(self.q.value("shadowbox_t", 3.0))
        except (TypeError, ValueError):
            self.shadowbox_t = 3.0
        self.shadowbox_t = max(shadow_box.T_MIN, min(shadow_box.T_MAX, self.shadowbox_t))
        try:
            self.shadowbox_border = float(self.q.value("shadowbox_border", 12.0))
        except (TypeError, ValueError):
            self.shadowbox_border = 12.0
        self.shadowbox_border = max(shadow_box.BORDER_MIN,
                                    min(shadow_box.BORDER_MAX, self.shadowbox_border))
        try:
            self.shadowbox_spacers = int(float(self.q.value("shadowbox_spacers", 2)))
        except (TypeError, ValueError):
            self.shadowbox_spacers = 2
        self.shadowbox_spacers = max(shadow_box.SPACERS_MIN,
                                     min(shadow_box.SPACERS_MAX, self.shadowbox_spacers))
        self.shadowbox_led = self._bool("shadowbox_led", True)
        self.shadowbox_pins = self._bool("shadowbox_pins", True)
        try:
            self.gear_teeth = int(float(self.q.value("gear_teeth", 20)))
        except (TypeError, ValueError):
            self.gear_teeth = 20
        self.gear_teeth = max(gears.TEETH_MIN, min(gears.TEETH_MAX, self.gear_teeth))
        try:
            self.gear_module = float(self.q.value("gear_module", 2.0))
        except (TypeError, ValueError):
            self.gear_module = 2.0
        self.gear_module = max(gears.MODULE_MIN, min(gears.MODULE_MAX, self.gear_module))
        try:
            self.gear_angle = float(self.q.value("gear_angle", 20.0))
        except (TypeError, ValueError):
            self.gear_angle = 20.0
        self.gear_angle = max(gears.ANGLE_MIN, min(gears.ANGLE_MAX, self.gear_angle))
        try:
            self.gear_bore = float(self.q.value("gear_bore", 5.0))
        except (TypeError, ValueError):
            self.gear_bore = 5.0
        self.gear_bore = max(0.0, self.gear_bore)
        try:
            self.gear_backlash = float(self.q.value("gear_backlash", 0.1))
        except (TypeError, ValueError):
            self.gear_backlash = 0.1
        self.gear_backlash = max(0.0, min(1.0, self.gear_backlash))
        try:
            self.gear_thickness = float(self.q.value("gear_thickness", 8.0))
        except (TypeError, ValueError):
            self.gear_thickness = 8.0
        self.gear_thickness = max(1.0, min(100.0, self.gear_thickness))
        try:
            self.box3d_length = float(self.q.value("box3d_length", 80.0))
        except (TypeError, ValueError):
            self.box3d_length = 80.0
        self.box3d_length = max(1.0, min(500.0, self.box3d_length))
        try:
            self.box3d_width = float(self.q.value("box3d_width", 50.0))
        except (TypeError, ValueError):
            self.box3d_width = 50.0
        self.box3d_width = max(1.0, min(500.0, self.box3d_width))
        try:
            self.box3d_height = float(self.q.value("box3d_height", 30.0))
        except (TypeError, ValueError):
            self.box3d_height = 30.0
        self.box3d_height = max(1.0, min(500.0, self.box3d_height))
        try:
            self.box3d_wall = float(self.q.value("box3d_wall", 2.0))
        except (TypeError, ValueError):
            self.box3d_wall = 2.0
        self.box3d_wall = max(enclosure.WALL_MIN, min(20.0, self.box3d_wall))
        try:
            self.box3d_floor = float(self.q.value("box3d_floor", 2.0))
        except (TypeError, ValueError):
            self.box3d_floor = 2.0
        self.box3d_floor = max(enclosure.FLOOR_MIN, min(20.0, self.box3d_floor))
        try:
            self.box3d_radius = float(self.q.value("box3d_radius", 3.0))
        except (TypeError, ValueError):
            self.box3d_radius = 3.0
        self.box3d_radius = max(0.0, min(100.0, self.box3d_radius))
        try:
            self.box3d_lid = float(self.q.value("box3d_lid", 2.0))
        except (TypeError, ValueError):
            self.box3d_lid = 2.0
        self.box3d_lid = max(enclosure.LID_MIN, min(20.0, self.box3d_lid))
        try:
            self.box3d_lip = float(self.q.value("box3d_lip", 3.0))
        except (TypeError, ValueError):
            self.box3d_lip = 3.0
        self.box3d_lip = max(0.0, min(50.0, self.box3d_lip))
        try:
            # the clearance of the screw holes is the clearance this printer already proved
            self.box3d_clearance = float(self.q.value("box3d_clearance",
                                                      self.screw_hole_clearance))
        except (TypeError, ValueError):
            self.box3d_clearance = self.screw_hole_clearance
        self.box3d_clearance = max(0.0, min(enclosure.CLEARANCE_MAX, self.box3d_clearance))
        self.box3d_screws = str(self.q.value("box3d_screws", "") or "").strip()
        if self.box3d_screws not in enclosure.SCREW_SIZES:
            self.box3d_screws = ""
        try:
            self.box3d_vents = int(float(self.q.value("box3d_vents", 0)))
        except (TypeError, ValueError):
            self.box3d_vents = 0
        self.box3d_vents = max(0, min(enclosure.VENTS_MAX, self.box3d_vents))
        self.box3d_board = str(self.q.value("box3d_board", "") or "")
        if self.box3d_board not in enclosure.BOARDS:
            self.box3d_board = ""
        try:
            self.box3d_board_height = float(self.q.value("box3d_board_height", 5.0))
        except (TypeError, ValueError):
            self.box3d_board_height = 5.0
        self.box3d_board_height = max(enclosure.BOARD_HEIGHT_MIN,
                                      min(enclosure.BOARD_HEIGHT_MAX, self.box3d_board_height))
        self.project_box_kicad = str(self.q.value("project_box_kicad", "") or "")
        if self.project_box_kicad and not os.path.isfile(self.project_box_kicad):
            self.project_box_kicad = ""      # the file is gone: no board, quietly
        try:
            self.knob_diameter = float(self.q.value("knob_diameter", 30.0))
        except (TypeError, ValueError):
            self.knob_diameter = 30.0
        self.knob_diameter = max(knob.DIAMETER_MIN, min(knob.DIAMETER_MAX, self.knob_diameter))
        try:
            self.knob_height = float(self.q.value("knob_height", 12.0))
        except (TypeError, ValueError):
            self.knob_height = 12.0
        self.knob_height = max(knob.HEIGHT_MIN, min(knob.HEIGHT_MAX, self.knob_height))
        self.knob_grip = str(self.q.value("knob_grip", "knurl"))
        if self.knob_grip not in knob.KNOB_GRIPS:
            self.knob_grip = "knurl"
        try:
            self.knob_lobes = int(float(self.q.value("knob_lobes", 6)))
        except (TypeError, ValueError):
            self.knob_lobes = 6
        self.knob_lobes = max(knob.LOBES_MIN, min(knob.LOBES_MAX, self.knob_lobes))
        self.knob_kind = str(self.q.value("knob_kind", "nut"))
        if self.knob_kind not in knob.KNOB_KINDS:
            self.knob_kind = "nut"
        self.knob_bore = str(self.q.value("knob_bore", "M4"))
        if self.knob_bore not in threads.SCREW_HOLES:
            self.knob_bore = "M4"
        try:
            # the clearance of the screw holes is the clearance this printer already proved
            self.knob_clearance = float(self.q.value("knob_clearance",
                                                     self.screw_hole_clearance))
        except (TypeError, ValueError):
            self.knob_clearance = self.screw_hole_clearance
        self.knob_clearance = max(0.0, min(knob.CLEARANCE_MAX, self.knob_clearance))
        try:
            self.knob_shaft_d = float(self.q.value("knob_shaft_d", 6.0))
        except (TypeError, ValueError):
            self.knob_shaft_d = 6.0
        self.knob_shaft_d = max(0.5, min(50.0, self.knob_shaft_d))
        try:
            self.knob_flat = float(self.q.value("knob_flat", 0.5))
        except (TypeError, ValueError):
            self.knob_flat = 0.5
        self.knob_flat = max(0.0, min(10.0, self.knob_flat))
        try:
            self.standoff_height = float(self.q.value("standoff_height", 10.0))
        except (TypeError, ValueError):
            self.standoff_height = 10.0
        self.standoff_height = max(standoff.HEIGHT_MIN,
                                   min(standoff.HEIGHT_MAX, self.standoff_height))
        try:
            self.standoff_outer = float(self.q.value("standoff_outer", 6.0))
        except (TypeError, ValueError):
            self.standoff_outer = 6.0
        self.standoff_outer = max(standoff.OUTER_MIN, min(standoff.OUTER_MAX, self.standoff_outer))
        self.standoff_shape = str(self.q.value("standoff_shape", "round"))
        if self.standoff_shape not in standoff.STANDOFF_SHAPES:
            self.standoff_shape = "round"
        self.standoff_kind = str(self.q.value("standoff_kind", "through"))
        if self.standoff_kind not in standoff.STANDOFF_KINDS:
            self.standoff_kind = "through"
        self.standoff_bore = str(self.q.value("standoff_bore", "M3"))
        if self.standoff_bore not in threads.SCREW_HOLES:
            self.standoff_bore = "M3"
        try:
            # the clearance of the screw holes is the clearance this printer already proved
            self.standoff_clearance = float(self.q.value("standoff_clearance",
                                                         self.screw_hole_clearance))
        except (TypeError, ValueError):
            self.standoff_clearance = self.screw_hole_clearance
        self.standoff_clearance = max(0.0,
                                      min(standoff.CLEARANCE_MAX, self.standoff_clearance))
        try:
            self.standoff_count = int(float(self.q.value("standoff_count", 1)))
        except (TypeError, ValueError):
            self.standoff_count = 1
        self.standoff_count = max(standoff.COUNT_MIN, min(standoff.COUNT_MAX, self.standoff_count))
        self.label_text = str(self.q.value("label_text", "Volura")).strip() or "Volura"
        try:
            self.label_height = float(self.q.value("label_height", 8.0))
        except (TypeError, ValueError):
            self.label_height = 8.0
        self.label_height = max(label_plate.HEIGHT_MIN,
                                min(label_plate.HEIGHT_MAX, self.label_height))
        try:
            self.label_thickness = float(self.q.value("label_thickness", 2.0))
        except (TypeError, ValueError):
            self.label_thickness = 2.0
        self.label_thickness = max(label_plate.THICKNESS_MIN,
                                   min(label_plate.THICKNESS_MAX, self.label_thickness))
        try:
            self.label_relief = float(self.q.value("label_relief", 0.8))
        except (TypeError, ValueError):
            self.label_relief = 0.8
        self.label_relief = max(label_plate.RELIEF_MIN,
                                min(label_plate.RELIEF_MAX, self.label_relief))
        self.label_mode = str(self.q.value("label_mode", "raised"))
        if self.label_mode not in label_plate.LABEL_MODES:
            self.label_mode = "raised"
        try:
            self.label_margin = float(self.q.value("label_margin", 3.0))
        except (TypeError, ValueError):
            self.label_margin = 3.0
        self.label_margin = max(label_plate.MARGIN_MIN,
                                min(label_plate.MARGIN_MAX, self.label_margin))
        try:
            self.label_radius = float(self.q.value("label_radius", 2.0))
        except (TypeError, ValueError):
            self.label_radius = 2.0
        self.label_radius = max(0.0, min(20.0, self.label_radius))
        try:
            self.label_hole = float(self.q.value("label_hole", 0.0))
        except (TypeError, ValueError):
            self.label_hole = 0.0
        self.label_hole = max(0.0, min(label_plate.HOLE_MAX, self.label_hole))
        self.braille_text = str(self.q.value("braille_text", "Volura")).strip() or "Volura"
        try:
            self.braille_margin = float(self.q.value("braille_margin", 4.0))
        except (TypeError, ValueError):
            self.braille_margin = 4.0
        self.braille_margin = max(braille.MARGIN_MIN,
                                  min(braille.MARGIN_MAX, self.braille_margin))
        try:
            self.braille_thickness = float(self.q.value("braille_thickness", 2.0))
        except (TypeError, ValueError):
            self.braille_thickness = 2.0
        self.braille_thickness = max(braille.THICKNESS_MIN,
                                     min(braille.THICKNESS_MAX, self.braille_thickness))
        try:
            self.braille_radius = float(self.q.value("braille_radius", 2.0))
        except (TypeError, ValueError):
            self.braille_radius = 2.0
        self.braille_radius = max(0.0, min(20.0, self.braille_radius))
        try:
            self.braille_hole = float(self.q.value("braille_hole", 0.0))
        except (TypeError, ValueError):
            self.braille_hole = 0.0
        self.braille_hole = max(0.0, min(braille.HOLE_MAX, self.braille_hole))
        self.braille_letters = self._bool("braille_letters", True)
        self.qr_text = (str(self.q.value("qr_text", "https://volura.example")).strip()
                        or "https://volura.example")
        self.qr_ecc = str(self.q.value("qr_ecc", "M"))
        if self.qr_ecc not in qr.ECC_LEVELS:
            self.qr_ecc = "M"
        try:
            self.qr_module = float(self.q.value("qr_module", qr.MODULE_START))
        except (TypeError, ValueError):
            self.qr_module = qr.MODULE_START
        self.qr_module = max(qr.MODULE_MIN, min(qr.MODULE_MAX, self.qr_module))
        try:
            self.qr_thickness = float(self.q.value("qr_thickness", 2.0))
        except (TypeError, ValueError):
            self.qr_thickness = 2.0
        self.qr_thickness = max(qr.THICKNESS_MIN, min(qr.THICKNESS_MAX, self.qr_thickness))
        try:
            self.qr_relief = float(self.q.value("qr_relief", 0.8))
        except (TypeError, ValueError):
            self.qr_relief = 0.8
        self.qr_relief = max(qr.RELIEF_MIN, min(qr.RELIEF_MAX, self.qr_relief))
        self.qr_mode = str(self.q.value("qr_mode", "raised"))
        if self.qr_mode not in qr.TAG_MODES:
            self.qr_mode = "raised"
        try:
            self.qr_quiet = int(float(self.q.value("qr_quiet", qr.QUIET_DEFAULT)))
        except (TypeError, ValueError):
            self.qr_quiet = qr.QUIET_DEFAULT
        self.qr_quiet = max(qr.QUIET_MIN, min(qr.QUIET_MAX, self.qr_quiet))
        try:
            self.qr_radius = float(self.q.value("qr_radius", 2.0))
        except (TypeError, ValueError):
            self.qr_radius = 2.0
        self.qr_radius = max(0.0, min(20.0, self.qr_radius))
        try:
            self.qr_hole = float(self.q.value("qr_hole", 0.0))
        except (TypeError, ValueError):
            self.qr_hole = 0.0
        self.qr_hole = max(0.0, min(qr.HOLE_MAX, self.qr_hole))
        self.qr_caption = str(self.q.value("qr_caption", "")).strip()
        # the code and its plate are two filaments, so both start in the colors a camera reads
        self.qr_plate_color = str(self.q.value("qr_plate_color", "#f2f2f2")).strip()
        if not QColor(self.qr_plate_color).isValid():
            self.qr_plate_color = "#f2f2f2"
        self.qr_code_color = str(self.q.value("qr_code_color", "#000000")).strip()
        if not QColor(self.qr_code_color).isValid():
            self.qr_code_color = "#000000"
        self.text3d_text = str(self.q.value("text3d_text", "Volura")).strip() or "Volura"
        self.text3d_family = str(self.q.value("text3d_family", "")).strip()
        try:
            self.text3d_height = float(self.q.value("text3d_height", 10.0))
        except (TypeError, ValueError):
            self.text3d_height = 10.0
        self.text3d_height = max(text3d.HEIGHT_MIN,
                                 min(text3d.HEIGHT_MAX, self.text3d_height))
        try:
            self.text3d_depth = float(self.q.value("text3d_depth", 3.0))
        except (TypeError, ValueError):
            self.text3d_depth = 3.0
        self.text3d_depth = max(text3d.DEPTH_MIN, min(text3d.DEPTH_MAX, self.text3d_depth))
        self.text3d_bold = self._bool("text3d_bold", False)
        self.text3d_align = str(self.q.value("text3d_align", "left"))
        if self.text3d_align not in text3d.ALIGNMENTS:
            self.text3d_align = "left"
        self.text3d_path = str(self.q.value("text3d_path", "straight"))
        if self.text3d_path not in text3d.PATHS:
            self.text3d_path = "straight"
        try:
            self.text3d_radius = float(self.q.value("text3d_radius", text3d.RADIUS_START))
        except (TypeError, ValueError):
            self.text3d_radius = text3d.RADIUS_START
        self.text3d_radius = max(text3d.RADIUS_MIN,
                                 min(text3d.RADIUS_MAX, self.text3d_radius))
        self.text3d_inside = self._bool("text3d_inside", False)
        self.face_text_source = str(self.q.value("face_text_source", "text"))
        if self.face_text_source not in face_text.SOURCES:
            self.face_text_source = "text"
        self.face_text_mode = str(self.q.value("face_text_mode", "raised"))
        if self.face_text_mode not in face_text.MODES:
            self.face_text_mode = "raised"
        self.face_text_file = str(self.q.value("face_text_file", "")).strip()
        try:
            self.face_text_width = float(self.q.value("face_text_width", face_text.WIDTH_START))
        except (TypeError, ValueError):
            self.face_text_width = face_text.WIDTH_START
        self.face_text_width = max(face_text.WIDTH_MIN,
                                   min(face_text.WIDTH_MAX, self.face_text_width))
        self.face_text_ecc = str(self.q.value("face_text_ecc", "M"))
        if self.face_text_ecc not in qr.ECC_LEVELS:
            self.face_text_ecc = "M"
        try:
            self.face_text_relief = float(self.q.value("face_text_relief", 0.8))
        except (TypeError, ValueError):
            self.face_text_relief = 0.8
        self.face_text_relief = max(face_text.RELIEF_MIN,
                                    min(face_text.RELIEF_MAX, self.face_text_relief))
        try:
            self.face_text_rotation = float(self.q.value("face_text_rotation", 0.0))
        except (TypeError, ValueError):
            self.face_text_rotation = 0.0
        self.face_text_rotation = max(face_text.ROTATION_MIN,
                                      min(face_text.ROTATION_MAX, self.face_text_rotation))
        try:
            self.face_text_offset_x = float(self.q.value("face_text_offset_x", 0.0))
        except (TypeError, ValueError):
            self.face_text_offset_x = 0.0
        try:
            self.face_text_offset_y = float(self.q.value("face_text_offset_y", 0.0))
        except (TypeError, ValueError):
            self.face_text_offset_y = 0.0
        self.face_text_color = str(self.q.value("face_text_color", "")).strip()
        # empty means: the color of the part itself, which is only known when the dialog opens
        if self.face_text_color and not QColor(self.face_text_color).isValid():
            self.face_text_color = ""
        self.face_texture_pattern = str(self.q.value("face_texture_pattern", "knurl"))
        if self.face_texture_pattern not in face_texture.PATTERNS:
            self.face_texture_pattern = "knurl"
        self.face_texture_mode = str(self.q.value("face_texture_mode", "cut"))
        if self.face_texture_mode not in face_texture.MODES:
            self.face_texture_mode = "cut"
        try:
            self.face_texture_pitch = float(self.q.value("face_texture_pitch",
                                                         face_texture.PITCH_START))
        except (TypeError, ValueError):
            self.face_texture_pitch = face_texture.PITCH_START
        self.face_texture_pitch = max(face_texture.PITCH_MIN,
                                      min(face_texture.PITCH_MAX, self.face_texture_pitch))
        try:
            self.face_texture_depth = float(self.q.value("face_texture_depth",
                                                         face_texture.DEPTH_START))
        except (TypeError, ValueError):
            self.face_texture_depth = face_texture.DEPTH_START
        self.face_texture_depth = max(face_texture.DEPTH_MIN,
                                      min(face_texture.DEPTH_MAX, self.face_texture_depth))
        try:
            self.face_texture_angle = float(self.q.value("face_texture_angle", 0.0))
        except (TypeError, ValueError):
            self.face_texture_angle = 0.0
        self.face_texture_angle = max(face_texture.ANGLE_MIN,
                                      min(face_texture.ANGLE_MAX, self.face_texture_angle))
        try:
            self.face_texture_margin = float(self.q.value("face_texture_margin",
                                                          face_texture.MARGIN_START))
        except (TypeError, ValueError):
            self.face_texture_margin = face_texture.MARGIN_START
        self.face_texture_margin = max(face_texture.MARGIN_MIN,
                                       min(face_texture.MARGIN_MAX, self.face_texture_margin))
        self.wrap_text_source = str(self.q.value("wrap_text_source", "text"))
        if self.wrap_text_source not in wrap_text.SOURCES:
            self.wrap_text_source = "text"
        self.wrap_text_mode = str(self.q.value("wrap_text_mode", "raise"))
        if self.wrap_text_mode not in wrap_text.MODES:
            self.wrap_text_mode = "raise"
        try:
            self.wrap_text_depth = float(self.q.value("wrap_text_depth", wrap_text.DEPTH_START))
        except (TypeError, ValueError):
            self.wrap_text_depth = wrap_text.DEPTH_START
        self.wrap_text_depth = max(wrap_text.DEPTH_MIN,
                                   min(wrap_text.DEPTH_MAX, self.wrap_text_depth))
        try:
            self.wrap_text_angle = float(self.q.value("wrap_text_angle", 0.0))
        except (TypeError, ValueError):
            self.wrap_text_angle = 0.0
        self.wrap_text_angle = max(-360.0, min(360.0, self.wrap_text_angle))
        try:
            self.wrap_text_offset = float(self.q.value("wrap_text_offset", 0.0))
        except (TypeError, ValueError):
            self.wrap_text_offset = 0.0
        self.wrap_text_color = str(self.q.value("wrap_text_color", "")).strip()
        if self.wrap_text_color and not QColor(self.wrap_text_color).isValid():
            self.wrap_text_color = ""
        try:
            self.clip_cable_d = float(self.q.value("clip_cable_d", 6.0))
        except (TypeError, ValueError):
            self.clip_cable_d = 6.0
        self.clip_cable_d = max(cable_clip.CABLE_MIN,
                                min(cable_clip.CABLE_MAX, self.clip_cable_d))
        try:
            self.clip_width = float(self.q.value("clip_width", 8.0))
        except (TypeError, ValueError):
            self.clip_width = 8.0
        self.clip_width = max(cable_clip.WIDTH_MIN,
                              min(cable_clip.WIDTH_MAX, self.clip_width))
        try:
            self.clip_wall = float(self.q.value("clip_wall", 1.6))
        except (TypeError, ValueError):
            self.clip_wall = 1.6
        self.clip_wall = max(cable_clip.WALL_MIN, min(cable_clip.WALL_MAX, self.clip_wall))
        try:
            self.clip_opening = float(self.q.value("clip_opening", 0.8))
        except (TypeError, ValueError):
            self.clip_opening = 0.8
        self.clip_opening = max(cable_clip.OPENING_MIN,
                                min(cable_clip.OPENING_MAX, self.clip_opening))
        try:
            self.clip_base = float(self.q.value("clip_base", 3.0))
        except (TypeError, ValueError):
            self.clip_base = 3.0
        self.clip_base = max(cable_clip.BASE_MIN, min(cable_clip.BASE_MAX, self.clip_base))
        self.clip_bore = str(self.q.value("clip_bore", "M3"))
        if self.clip_bore not in threads.SCREW_HOLES:
            self.clip_bore = "M3"
        try:
            self.clip_count = int(float(self.q.value("clip_count", 1)))
        except (TypeError, ValueError):
            self.clip_count = 1
        self.clip_count = max(cable_clip.COUNT_MIN, min(cable_clip.COUNT_MAX, self.clip_count))
        try:
            self.hinge_length = float(self.q.value("hinge_length", 40.0))
        except (TypeError, ValueError):
            self.hinge_length = 40.0
        self.hinge_length = max(hinge.LENGTH_MIN, min(hinge.LENGTH_MAX, self.hinge_length))
        try:
            self.hinge_width = float(self.q.value("hinge_width", 15.0))
        except (TypeError, ValueError):
            self.hinge_width = 15.0
        self.hinge_width = max(hinge.WIDTH_MIN, min(hinge.WIDTH_MAX, self.hinge_width))
        try:
            self.hinge_thickness = float(self.q.value("hinge_thickness", 2.0))
        except (TypeError, ValueError):
            self.hinge_thickness = 2.0
        self.hinge_thickness = max(hinge.THICKNESS_MIN,
                                   min(hinge.THICKNESS_MAX, self.hinge_thickness))
        try:
            self.hinge_knuckles = int(float(self.q.value("hinge_knuckles", 5)))
        except (TypeError, ValueError):
            self.hinge_knuckles = 5
        self.hinge_knuckles = max(hinge.KNUCKLES_MIN,
                                  min(hinge.KNUCKLES_MAX, self.hinge_knuckles))
        try:
            self.hinge_clearance = float(self.q.value("hinge_clearance", 0.3))
        except (TypeError, ValueError):
            self.hinge_clearance = 0.3
        self.hinge_clearance = max(hinge.CLEARANCE_MIN,
                                   min(hinge.CLEARANCE_MAX, self.hinge_clearance))
        try:
            self.hinge_pin_d = float(self.q.value("hinge_pin_d", 3.0))
        except (TypeError, ValueError):
            self.hinge_pin_d = 3.0
        self.hinge_pin_d = max(hinge.PIN_MIN, min(hinge.PIN_MAX, self.hinge_pin_d))
        try:
            self.hinge_face_offset = float(self.q.value("hinge_face_offset", 0.0))
        except (TypeError, ValueError):
            self.hinge_face_offset = 0.0
        self.hinge_face_offset = max(-hinge_place.OFFSET_MAX,
                                     min(hinge_place.OFFSET_MAX, self.hinge_face_offset))
        try:
            self.box_pin_d = float(self.q.value("box_pin_d", boxgen.HINGE_PIN_D))
        except (TypeError, ValueError):
            self.box_pin_d = boxgen.HINGE_PIN_D
        self.box_pin_d = max(0.5, min(10.0, self.box_pin_d))
        try:
            self.hinge_face_count = int(float(self.q.value("hinge_face_count", 1)))
        except (TypeError, ValueError):
            self.hinge_face_count = 1
        self.hinge_face_count = max(hinge_place.COUNT_MIN,
                                    min(hinge_place.COUNT_MAX, self.hinge_face_count))
        try:
            self.ball_joint_ball = float(self.q.value("ball_joint_ball", 12.0))
        except (TypeError, ValueError):
            self.ball_joint_ball = 12.0
        self.ball_joint_ball = max(ball_joint.BALL_MIN,
                                   min(ball_joint.BALL_MAX, self.ball_joint_ball))
        try:
            self.ball_joint_clearance = float(self.q.value("ball_joint_clearance", 0.3))
        except (TypeError, ValueError):
            self.ball_joint_clearance = 0.3
        self.ball_joint_clearance = max(ball_joint.CLEARANCE_MIN,
                                        min(ball_joint.CLEARANCE_MAX,
                                            self.ball_joint_clearance))
        try:
            self.ball_joint_stem = float(self.q.value("ball_joint_stem", 3.0))
        except (TypeError, ValueError):
            self.ball_joint_stem = 3.0
        self.ball_joint_stem = max(ball_joint.STEM_MIN,
                                   min(ball_joint.STEM_MAX, self.ball_joint_stem))
        try:
            self.ball_joint_swing = float(self.q.value("ball_joint_swing", 35.0))
        except (TypeError, ValueError):
            self.ball_joint_swing = 35.0
        self.ball_joint_swing = max(ball_joint.SWING_MIN,
                                    min(ball_joint.SWING_MAX, self.ball_joint_swing))
        try:
            self.ball_joint_wall = float(self.q.value("ball_joint_wall", 2.5))
        except (TypeError, ValueError):
            self.ball_joint_wall = 2.5
        self.ball_joint_wall = max(ball_joint.WALL_MIN,
                                   min(ball_joint.WALL_MAX, self.ball_joint_wall))
        try:
            self.ball_joint_base = float(self.q.value("ball_joint_base", 3.0))
        except (TypeError, ValueError):
            self.ball_joint_base = 3.0
        self.ball_joint_base = max(ball_joint.BASE_MIN,
                                   min(ball_joint.BASE_MAX, self.ball_joint_base))
        try:
            self.ball_joint_stem_len = float(self.q.value("ball_joint_stem_len", 12.0))
        except (TypeError, ValueError):
            self.ball_joint_stem_len = 12.0
        self.ball_joint_stem_len = max(ball_joint.STEM_LEN_MIN,
                                       min(ball_joint.STEM_LEN_MAX, self.ball_joint_stem_len))
        try:
            self.ball_joint_grip = int(float(self.q.value("ball_joint_grip",
                                                          ball_joint.GRIP_DEFAULT)))
        except (TypeError, ValueError):
            self.ball_joint_grip = ball_joint.GRIP_DEFAULT
        self.ball_joint_grip = max(ball_joint.GRIP_MIN,
                                   min(ball_joint.GRIP_MAX, self.ball_joint_grip))
        self.snap_material = str(self.q.value("snap_material", "PLA"))
        if self.snap_material not in snap_fit.MATERIALS:
            self.snap_material = "PLA"
        try:
            self.snap_length = float(self.q.value("snap_length", 15.0))
        except (TypeError, ValueError):
            self.snap_length = 15.0
        self.snap_length = max(snap_fit.LENGTH_MIN, min(snap_fit.LENGTH_MAX, self.snap_length))
        try:
            self.snap_thickness = float(self.q.value("snap_thickness", 1.6))
        except (TypeError, ValueError):
            self.snap_thickness = 1.6
        self.snap_thickness = max(snap_fit.THICKNESS_MIN,
                                  min(snap_fit.THICKNESS_MAX, self.snap_thickness))
        try:
            self.snap_width = float(self.q.value("snap_width", 8.0))
        except (TypeError, ValueError):
            self.snap_width = 8.0
        self.snap_width = max(snap_fit.WIDTH_MIN, min(snap_fit.WIDTH_MAX, self.snap_width))
        try:
            self.snap_undercut = float(self.q.value("snap_undercut", 1.0))
        except (TypeError, ValueError):
            self.snap_undercut = 1.0
        self.snap_undercut = max(snap_fit.UNDERCUT_MIN,
                                 min(snap_fit.UNDERCUT_MAX, self.snap_undercut,
                                     snap_fit.UNDERCUT_MAX_OF_T * self.snap_thickness))
        self.snap_releasable = self._bool("snap_releasable", False)
        self.spring_kind = str(self.q.value("spring_kind", "zigzag"))
        if self.spring_kind not in spring.KINDS:
            self.spring_kind = "zigzag"
        self.spring_material = str(self.q.value("spring_material", "PLA"))
        if self.spring_material not in spring.MATERIALS:
            self.spring_material = "PLA"
        for key, default, lo, hi in (
                ("spring_length", 20.0, spring.LENGTH_MIN, spring.LENGTH_MAX),
                ("spring_thickness", 1.2, spring.THICKNESS_MIN, spring.THICKNESS_MAX),
                ("spring_gap", 2.5, spring.GAP_MIN, spring.GAP_MAX),
                ("spring_height", 5.0, spring.HEIGHT_MIN, spring.HEIGHT_MAX),
                ("spring_hole", 3.2, 0.0, spring.HOLE_MAX),
                ("spring_inner", 4.0, spring.INNER_MIN, spring.INNER_MAX),
                ("spring_bore", 5.0, 0.0, spring.BORE_MAX),
                ("spring_lug", 3.2, 0.0, spring.LUG)):
            try:
                value = float(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        for key, default, lo, hi in (
                ("spring_folds", 6, spring.FOLDS_MIN, spring.FOLDS_MAX),
                ("spring_turns", 4, spring.TURNS_MIN, spring.TURNS_MAX)):
            try:
                value = int(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        self.battery_cell = str(self.q.value("battery_cell", "AA"))
        if self.battery_cell not in battery_holder.CELLS:
            self.battery_cell = "AA"
        try:
            self.battery_count = int(float(self.q.value("battery_count", 2)))
        except (TypeError, ValueError):
            self.battery_count = 2
        self.battery_count = max(battery_holder.COUNT_MIN,
                                 min(battery_holder.COUNT_MAX, self.battery_count))
        try:
            self.battery_wall = float(self.q.value("battery_wall", 1.6))
        except (TypeError, ValueError):
            self.battery_wall = 1.6
        self.battery_wall = max(battery_holder.WALL_MIN,
                                min(battery_holder.WALL_MAX, self.battery_wall))
        try:
            self.battery_clearance = float(self.q.value("battery_clearance", 0.4))
        except (TypeError, ValueError):
            self.battery_clearance = 0.4
        self.battery_clearance = max(battery_holder.CLEARANCE_MIN,
                                     min(battery_holder.CLEARANCE_MAX, self.battery_clearance))
        try:
            self.battery_grip = float(self.q.value("battery_grip", 0.05))
        except (TypeError, ValueError):
            self.battery_grip = 0.05
        self.battery_grip = max(battery_holder.GRIP_MIN,
                                min(battery_holder.GRIP_MAX, self.battery_grip))
        self.battery_screw = str(self.q.value("battery_screw", "M3"))
        if self.battery_screw not in battery_holder.SCREWS:
            self.battery_screw = "M3"
        try:
            self.bin_length = float(self.q.value("bin_length", 80.0))
        except (TypeError, ValueError):
            self.bin_length = 80.0
        self.bin_length = max(storage_bin.LENGTH_MIN,
                              min(storage_bin.LENGTH_MAX, self.bin_length))
        try:
            self.bin_width = float(self.q.value("bin_width", 60.0))
        except (TypeError, ValueError):
            self.bin_width = 60.0
        self.bin_width = max(storage_bin.WIDTH_MIN, min(storage_bin.WIDTH_MAX, self.bin_width))
        try:
            self.bin_height = float(self.q.value("bin_height", 40.0))
        except (TypeError, ValueError):
            self.bin_height = 40.0
        self.bin_height = max(storage_bin.HEIGHT_MIN,
                              min(storage_bin.HEIGHT_MAX, self.bin_height))
        try:
            self.bin_wall = float(self.q.value("bin_wall", 1.6))
        except (TypeError, ValueError):
            self.bin_wall = 1.6
        self.bin_wall = max(storage_bin.WALL_MIN, min(storage_bin.WALL_MAX, self.bin_wall))
        try:
            self.bin_floor = float(self.q.value("bin_floor", 1.2))
        except (TypeError, ValueError):
            self.bin_floor = 1.2
        self.bin_floor = max(storage_bin.FLOOR_MIN, min(storage_bin.FLOOR_MAX, self.bin_floor))
        try:
            self.bin_radius = float(self.q.value("bin_radius", 4.0))
        except (TypeError, ValueError):
            self.bin_radius = 4.0
        self.bin_radius = max(storage_bin.RADIUS_MIN,
                              min(storage_bin.RADIUS_MAX, self.bin_radius))
        try:
            self.bin_cols = int(float(self.q.value("bin_cols", 1)))
        except (TypeError, ValueError):
            self.bin_cols = 1
        self.bin_cols = max(storage_bin.COLS_MIN, min(storage_bin.COLS_MAX, self.bin_cols))
        try:
            self.bin_rows = int(float(self.q.value("bin_rows", 1)))
        except (TypeError, ValueError):
            self.bin_rows = 1
        self.bin_rows = max(storage_bin.COLS_MIN, min(storage_bin.COLS_MAX, self.bin_rows))
        self.bin_label = self._bool("bin_label", True)
        self.bin_hanger = self._bool("bin_hanger", False)
        self.bin_stack = self._bool("bin_stack", False)
        self.bin_scoop = self._bool("bin_scoop", True)
        self.bin_label_text = str(self.q.value("bin_label_text", "") or "")
        try:
            self.rack_cols = int(float(self.q.value("rack_cols", 3)))
        except (TypeError, ValueError):
            self.rack_cols = 3
        self.rack_cols = max(bin_rack.COLS_MIN, min(bin_rack.COLS_MAX, self.rack_cols))
        try:
            self.rack_rows = int(float(self.q.value("rack_rows", 2)))
        except (TypeError, ValueError):
            self.rack_rows = 2
        self.rack_rows = max(bin_rack.ROWS_MIN, min(bin_rack.ROWS_MAX, self.rack_rows))
        try:
            self.rack_cell_w = float(self.q.value("rack_cell_w", 85.0))
        except (TypeError, ValueError):
            self.rack_cell_w = 85.0
        self.rack_cell_w = max(bin_rack.CELL_W_MIN, min(bin_rack.CELL_W_MAX, self.rack_cell_w))
        try:
            self.rack_cell_h = float(self.q.value("rack_cell_h", 50.0))
        except (TypeError, ValueError):
            self.rack_cell_h = 50.0
        self.rack_cell_h = max(bin_rack.CELL_H_MIN, min(bin_rack.CELL_H_MAX, self.rack_cell_h))
        try:
            self.rack_plate = float(self.q.value("rack_plate", 4.0))
        except (TypeError, ValueError):
            self.rack_plate = 4.0
        self.rack_plate = max(bin_rack.PLATE_MIN, min(bin_rack.PLATE_MAX, self.rack_plate))
        try:
            self.rack_panel_cols = int(float(self.q.value("rack_panel_cols", 0)))
        except (TypeError, ValueError):
            self.rack_panel_cols = 0
        self.rack_panel_cols = max(0, min(bin_rack.COLS_MAX, self.rack_panel_cols))
        try:
            self.chain_width = float(self.q.value("chain_width", 20.0))
        except (TypeError, ValueError):
            self.chain_width = 20.0
        self.chain_width = max(cable_chain.WIDTH_MIN, min(cable_chain.WIDTH_MAX, self.chain_width))
        try:
            self.chain_height = float(self.q.value("chain_height", 15.0))
        except (TypeError, ValueError):
            self.chain_height = 15.0
        self.chain_height = max(cable_chain.HEIGHT_MIN,
                                min(cable_chain.HEIGHT_MAX, self.chain_height))
        try:
            self.chain_wall = float(self.q.value("chain_wall", 2.0))
        except (TypeError, ValueError):
            self.chain_wall = 2.0
        self.chain_wall = max(cable_chain.WALL_MIN, min(cable_chain.WALL_MAX, self.chain_wall))
        try:
            self.chain_links = int(float(self.q.value("chain_links", 10)))
        except (TypeError, ValueError):
            self.chain_links = 10
        self.chain_links = max(cable_chain.LINKS_MIN, min(cable_chain.LINKS_MAX, self.chain_links))
        try:
            self.chain_bend = float(self.q.value("chain_bend", 60.0))
        except (TypeError, ValueError):
            self.chain_bend = 60.0
        self.chain_bend = max(cable_chain.BEND_MIN, min(cable_chain.BEND_MAX, self.chain_bend))
        self.grid_kind = str(self.q.value("grid_kind", "bin") or "bin")
        if self.grid_kind not in ("bin", "baseplate", "drawer"):
            self.grid_kind = "bin"
        for key, default, lo, hi in (("grid_cols", 2, gridfinity.COLS_MIN, gridfinity.COLS_MAX),
                                     ("grid_rows", 1, gridfinity.COLS_MIN, gridfinity.COLS_MAX),
                                     ("grid_units", 3, gridfinity.UNITS_MIN, gridfinity.UNITS_MAX),
                                     ("grid_divisions", 1, gridfinity.DIV_MIN, gridfinity.DIV_MAX)):
            try:
                value = int(float(self.q.value(key, default)))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        for key, default, lo, hi in (("gridfinity_drawer_w", gridfinity.DRAWER_W,
                                      gridfinity.DRAWER_MIN, gridfinity.DRAWER_MAX),
                                     ("gridfinity_drawer_d", gridfinity.DRAWER_D,
                                      gridfinity.DRAWER_MIN, gridfinity.DRAWER_MAX),
                                     ("gridfinity_clearance", gridfinity.CLEAR_DEFAULT,
                                      gridfinity.CLEAR_MIN, gridfinity.CLEAR_MAX)):
            try:
                value = float(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        self.gridfinity_joints = self._bool("gridfinity_joints", True)
        self.grid_lip = self._bool("grid_lip", True)
        self.peg_kind = str(self.q.value("peg_kind", "hook") or "hook")
        if self.peg_kind not in pegboard.KINDS:
            self.peg_kind = "hook"
        for key, default, lo, hi in (
                ("peg_width", pegboard.WIDTH_DEFAULT, pegboard.WIDTH_MIN, pegboard.WIDTH_MAX),
                ("peg_reach", pegboard.REACH_DEFAULT, pegboard.REACH_MIN, pegboard.REACH_MAX),
                ("peg_board", pegboard.BOARD, pegboard.BOARD_MIN, pegboard.BOARD_MAX),
                ("peg_size", pegboard.SIZE_DEFAULT, pegboard.SIZE_MIN, pegboard.SIZE_MAX),
                ("peg_standoff", pegboard.STANDOFF_DEFAULT, pegboard.STANDOFF_MIN,
                 pegboard.STANDOFF_MAX)):
            try:
                value = float(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        for key, default, lo, hi in (
                ("hose_d1", 12.0, hose_adapter.D_MIN, hose_adapter.D_MAX),
                ("hose_d2", 8.0, hose_adapter.D_MIN, hose_adapter.D_MAX),
                ("hose_wall", 1.6, hose_adapter.WALL_MIN, hose_adapter.WALL_MAX)):
            try:
                value = float(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        try:
            barbs = int(self.q.value("hose_barbs", 3))
        except (TypeError, ValueError):
            barbs = 3
        self.hose_barbs = max(hose_adapter.BARBS_MIN, min(hose_adapter.BARBS_MAX, barbs))
        self.hose_straight = self._bool("hose_straight", False)
        for key, default, lo, hi in (
                ("hose_clamp_diameter", 20.0, hose_clamp.DIAMETER_MIN, hose_clamp.DIAMETER_MAX),
                ("hose_clamp_thickness", 1.6, hose_clamp.THICKNESS_MIN,
                 hose_clamp.THICKNESS_MAX),
                ("hose_clamp_width", 8.0, hose_clamp.WIDTH_MIN, hose_clamp.WIDTH_MAX),
                ("hose_clamp_smaller", 2.0, hose_clamp.RANGE_MIN, hose_clamp.RANGE_MAX),
                ("hose_clamp_larger", 1.0, hose_clamp.RANGE_MIN, hose_clamp.RANGE_MAX),
                ("hose_clamp_squeeze", 0.6, 0.0, hose_clamp.RANGE_MAX),
                ("hose_clamp_pitch", 1.2, hose_clamp.PITCH_MIN, hose_clamp.PITCH_MAX)):
            try:
                value = float(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        self.hose_clamp_material = (str(self.q.value("hose_clamp_material", "PETG") or "PETG"))
        if self.hose_clamp_material not in hose_clamp.MATERIALS:
            self.hose_clamp_material = "PETG"
        for key, default, lo, hi in (
                ("loft_bottom_diameter", 20.0, 1.0, loft.SIZE_MAX),
                ("loft_bottom_width", 20.0, 1.0, loft.SIZE_MAX),
                ("loft_bottom_height", 20.0, 1.0, loft.SIZE_MAX),
                ("loft_top_diameter", 40.0, 1.0, loft.SIZE_MAX),
                ("loft_top_width", 40.0, 1.0, loft.SIZE_MAX),
                ("loft_top_height", 40.0, 1.0, loft.SIZE_MAX),
                ("loft_height", 50.0, loft.HEIGHT_MIN, loft.HEIGHT_MAX),
                ("loft_wall", loft.WALL_DEFAULT, loft.WALL_MIN, loft.WALL_MAX),
                ("loft_offset_x", 0.0, -loft.OFFSET_MAX, loft.OFFSET_MAX),
                ("loft_offset_y", 0.0, -loft.OFFSET_MAX, loft.OFFSET_MAX),
                ("loft_angle", 0.0, -loft.ANGLE_MAX, loft.ANGLE_MAX),
                ("loft_spigot_bottom", 0.0, loft.SPIGOT_MIN, loft.SPIGOT_MAX),
                ("loft_spigot_top", 0.0, loft.SPIGOT_MIN, loft.SPIGOT_MAX)):
            try:
                value = float(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        for key, default in (("loft_bottom_kind", "circle"), ("loft_top_kind", "circle")):
            value = str(self.q.value(key, default) or default).strip().lower()
            setattr(self, key, value if value in loft.OUTLINE_KINDS else default)
        self.loft_flare = str(self.q.value("loft_flare", "smooth") or "smooth").strip().lower()
        if self.loft_flare not in ("smooth", "linear"):
            self.loft_flare = "smooth"
        try:
            fan = int(self.q.value("fan_size", 80))
        except (TypeError, ValueError):
            fan = 80
        self.fan_size = fan if fan in fan_guard.FANS else 80
        self.fan_pattern = str(self.q.value("fan_pattern", "rings") or "rings")
        if self.fan_pattern not in fan_guard.PATTERNS:
            self.fan_pattern = "rings"
        for key, default, lo, hi in (
                ("fan_thickness", 2.0, fan_guard.THICK_MIN, fan_guard.THICK_MAX),
                ("fan_bar", 1.6, fan_guard.BAR_MIN, fan_guard.BAR_MAX),
                ("fan_gap", 4.0, fan_guard.GAP_MIN, fan_guard.GAP_MAX)):
            try:
                value = float(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        for key, default, lo, hi in (
                ("grommet_hole", 60.0, grommet.HOLE_MIN, grommet.HOLE_MAX),
                ("grommet_desk", 25.0, grommet.DESK_MIN, grommet.DESK_MAX),
                ("grommet_flange", 8.0, grommet.FLANGE_MIN, grommet.FLANGE_MAX),
                ("grommet_wall", 2.0, grommet.WALL_MIN, grommet.WALL_MAX),
                ("grommet_slot", 20.0, 0.0, 0.5 * grommet.HOLE_MAX)):
            try:
                value = float(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        self.grommet_lid = self._bool("grommet_lid", True)
        for key, default, lo, hi in (
                ("bracket_leg_a", 40.0, bracket.LEG_MIN, bracket.LEG_MAX),
                ("bracket_leg_b", 40.0, bracket.LEG_MIN, bracket.LEG_MAX),
                ("bracket_width", 20.0, bracket.WIDTH_MIN, bracket.WIDTH_MAX),
                ("bracket_thickness", 4.0, bracket.THICK_MIN, bracket.THICK_MAX),
                ("bracket_fillet", 4.0, 0.0, bracket.FILLET_MAX * bracket.THICK_MAX)):
            try:
                value = float(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        try:
            holes = int(self.q.value("bracket_holes", 2))
        except (TypeError, ValueError):
            holes = 2
        self.bracket_holes = max(bracket.HOLES_MIN, min(bracket.HOLES_MAX, holes))
        self.bracket_screw = str(self.q.value("bracket_screw", "M4"))
        if self.bracket_screw not in bracket.SCREWS:
            self.bracket_screw = "M4"
        self.bracket_countersink = self._bool("bracket_countersink", True)
        self.bracket_gussets = self._bool("bracket_gussets", True)
        # File > Slice: the printer, nozzle, material and quality last sliced with, and the
        # name of the preset that was chosen last
        for key in ("slice_printer", "slice_variant", "slice_material", "slice_quality",
                    "slice_adhesion", "slice_infill_pattern", "slice_changes",
                    "slice_change_command", "slice_preset"):
            setattr(self, key, str(self.q.value(key, "") or ""))
        if not self.slice_printer:
            self.slice_printer = "creality_ender3"
        # whether File > Slice prints with the numbers of 3D Printing > Calibrate Filament… for this
        # printer and filament: the tick in that dialog says so, and is remembered like the rest
        self.slice_calibration = self._bool("slice_calibration", True)
        try:
            self.slice_infill = max(0, min(100, int(float(self.q.value("slice_infill", 20)))))
        except (TypeError, ValueError):
            self.slice_infill = 20
        try:
            self.slice_support = max(0, min(2, int(float(self.q.value("slice_support", 0)))))
        except (TypeError, ValueError):
            self.slice_support = 0
        # how that support stands (slice_dialog.SUPPORT_STYLES); junk is what Cura grows anyway
        self.slice_support_style = str(self.q.value("slice_support_style", "normal") or "normal")
        if self.slice_support_style not in ("normal", "tree"):
            self.slice_support_style = "normal"
        try:            # how deep the skins of painted faces go (slice_dialog.PAINT_MIN/MAX)
            self.slice_paint = max(0.4, min(5.0, float(self.q.value("slice_paint", 1.0))))
        except (TypeError, ValueError):
            self.slice_paint = 1.0
        # File > Slice: the extras (slice_dialog) - off and 0 leave it to the profile
        self.slice_adaptive = self._bool("slice_adaptive", False)
        self.slice_ironing = self._bool("slice_ironing", False)
        self.slice_fuzzy = self._bool("slice_fuzzy", False)
        try:            # the fuzz of the fuzzy skin (slice_dialog.FUZZ_MIN/MAX)
            self.slice_fuzz = max(0.1, min(1.0, float(self.q.value("slice_fuzz", 0.3))))
        except (TypeError, ValueError):
            self.slice_fuzz = 0.3
        try:            # 0 leaves the number of walls to the profile
            self.slice_walls = max(0, min(10, int(float(self.q.value("slice_walls", 0)))))
        except (TypeError, ValueError):
            self.slice_walls = 0
        # where the seam of the print sits (slice_dialog.SEAMS); "" leaves it to the profile
        self.slice_seam = str(self.q.value("slice_seam", "") or "")
        # one wall spiralling up with a bottom under it: a vase
        self.slice_vase = self._bool("slice_vase", False)
        # how many solid layers under that vase: -1 leaves it to the profile
        # (slice_dialog.BOTTOM_MIN/BOTTOM_MAX)
        try:
            self.slice_vase_bottom = max(-1, min(99, int(float(self.q.value(
                "slice_vase_bottom", -1)))))
        except (TypeError, ValueError):
            self.slice_vase_bottom = -1
        # the picture the printer's screen shows of the print (gcode_thumbnail); the pair of
        # sizes most screens read, for a Volura that never chose one
        self.slice_thumbnail = (str(self.q.value("slice_thumbnail", "") or "")
                                or gcode_thumbnail.DEFAULT)
        # the presets of the user: one line of JSON each (volura.slice_presets)
        self.slice_presets = slice_presets.from_lines(self.q.value("slice_presets", []) or [])
        # File > Slice for Resin: the printer and what was chosen for the last resin print
        self.resin_printer = str(self.q.value("resin_printer", "") or "")
        self.resin_level = str(self.q.value("resin_level", "Medium") or "Medium")
        if self.resin_level not in ("Light", "Medium", "Heavy"):
            self.resin_level = "Medium"
        for key, default, lo, hi in (("resin_layer", 0.05, 0.01, 0.2),
                                     ("resin_exposure", 2.5, 0.1, 120.0),
                                     ("resin_bottom_exposure", 25.0, 1.0, 300.0),
                                     ("resin_density", 100.0, 25.0, 400.0),
                                     ("resin_elevation", 5.0, 0.0, 30.0),
                                     ("resin_wall", 2.5, 1.5, 6.0)):
            try:
                setattr(self, key, max(lo, min(hi, float(self.q.value(key, default)))))
            except (TypeError, ValueError):
                setattr(self, key, default)
        try:
            self.resin_bottom_layers = max(1, min(20, int(float(
                self.q.value("resin_bottom_layers", 4)))))
        except (TypeError, ValueError):
            self.resin_bottom_layers = 4
        self.resin_supports = self._bool("resin_supports", True)
        self.resin_pad = self._bool("resin_pad", True)
        self.resin_hollow = self._bool("resin_hollow", False)
        self.resin_drain = self._bool("resin_drain", True)
        for key, default, lo, hi in (
                ("tie_mount_base", 20.0, tie_mount.BASE_MIN, tie_mount.BASE_MAX),
                ("tie_mount_tie_width", 5.0, tie_mount.TIE_W_MIN, tie_mount.TIE_W_MAX),
                ("tie_mount_tie_thick", 1.5, tie_mount.TIE_T_MIN, tie_mount.TIE_T_MAX),
                ("tie_mount_height", 6.0, 2.0, tie_mount.HEIGHT_MAX)):
            try:
                value = float(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        try:
            ways = int(self.q.value("tie_mount_ways", 2))
        except (TypeError, ValueError):
            ways = 2
        self.tie_mount_ways = max(tie_mount.WAYS_MIN, min(tie_mount.WAYS_MAX, ways))
        self.tie_mount_screw = str(self.q.value("tie_mount_screw", "M4"))
        if self.tie_mount_screw not in tie_mount.SCREWS:
            self.tie_mount_screw = "M4"
        self.tie_mount_countersink = self._bool("tie_mount_countersink", True)
        for key, default, lo, hi in (
                ("bit_holder_depth", 10.0, bit_holder.DEPTH_MIN, bit_holder.DEPTH_MAX),
                ("bit_holder_fit", 0.15, bit_holder.FIT_MIN, bit_holder.FIT_MAX),
                ("bit_holder_pitch", 10.0, bit_holder.PITCH_MIN, bit_holder.PITCH_MAX),
                ("bit_holder_angle", 0.0, bit_holder.ANGLE_MIN, bit_holder.ANGLE_MAX)):
            try:
                value = float(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        for key, default, lo, hi in (
                ("bit_holder_cols", 6, bit_holder.COLS_MIN, bit_holder.COLS_MAX),
                ("bit_holder_rows", 2, bit_holder.ROWS_MIN, bit_holder.ROWS_MAX)):
            try:
                value = int(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        self.bit_holder_label = self._bool("bit_holder_label", True)
        for key, default, lo, hi in (
                ("card_holder_depth", 12.0, card_holder.DEPTH_MIN, card_holder.DEPTH_MAX),
                ("card_holder_fit", 0.3, card_holder.FIT_MIN, card_holder.FIT_MAX)):
            try:
                value = float(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        for key, default, lo, hi in (
                ("card_holder_sd", 4, card_holder.SD_MIN, card_holder.SD_MAX),
                ("card_holder_micro", 6, card_holder.MICRO_MIN, card_holder.MICRO_MAX),
                ("card_holder_usb", 0, card_holder.USB_MIN, card_holder.USB_MAX),
                ("card_holder_rows", 1, card_holder.ROWS_MIN, card_holder.ROWS_MAX)):
            try:
                value = int(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        for key, default, lo, hi in (
                ("wall_hook_reach", 30.0, wall_hook.REACH_MIN, wall_hook.REACH_MAX),
                ("wall_hook_rise", 15.0, wall_hook.RISE_MIN, wall_hook.RISE_MAX),
                ("wall_hook_width", 15.0, wall_hook.WIDTH_MIN, wall_hook.WIDTH_MAX),
                ("wall_hook_thickness", 5.0, wall_hook.THICK_MIN, wall_hook.THICK_MAX),
                ("wall_hook_plate", 50.0, 0.0, wall_hook.PLATE_MAX)):
            try:
                value = float(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        try:
            holes = int(self.q.value("wall_hook_holes", 2))
        except (TypeError, ValueError):
            holes = 2
        self.wall_hook_holes = max(wall_hook.HOLES_MIN, min(wall_hook.HOLES_MAX, holes))
        self.wall_hook_screw = str(self.q.value("wall_hook_screw", "M4"))
        if self.wall_hook_screw not in wall_hook.SCREWS:
            self.wall_hook_screw = "M4"
        self.wall_hook_countersink = self._bool("wall_hook_countersink", True)
        for key, default, lo, hi in (
                ("french_cleat_thickness", french_cleat.THICKNESS_DEFAULT,
                 french_cleat.THICKNESS_MIN, french_cleat.THICKNESS_MAX),
                ("french_cleat_height", french_cleat.HEIGHT_DEFAULT,
                 french_cleat.HEIGHT_MIN, french_cleat.HEIGHT_MAX),
                ("french_cleat_length", french_cleat.LENGTH_DEFAULT,
                 french_cleat.LENGTH_MIN, french_cleat.LENGTH_MAX),
                ("french_cleat_spacing", french_cleat.SPACING_DEFAULT,
                 french_cleat.SPACING_MIN, french_cleat.SPACING_MAX),
                ("french_cleat_width", french_cleat.WIDTH_DEFAULT,
                 french_cleat.WIDTH_MIN, french_cleat.WIDTH_MAX),
                ("french_cleat_reach", french_cleat.REACH_DEFAULT,
                 french_cleat.REACH_MIN, french_cleat.REACH_MAX),
                ("french_cleat_rod_d", french_cleat.ROD_D_DEFAULT,
                 french_cleat.ROD_D_MIN, french_cleat.ROD_D_MAX),
                ("french_cleat_bin_h", french_cleat.BIN_H_DEFAULT,
                 french_cleat.BIN_H_MIN, french_cleat.BIN_H_MAX),
                ("bearing_block_wall", 4.0, bearing_block.WALL_MIN, bearing_block.WALL_MAX),
                ("bearing_block_lip", 1.5, bearing_block.LIP_MIN, bearing_block.LIP_MAX),
                ("bearing_block_base", 6.0, bearing_block.BASE_MIN, bearing_block.BASE_MAX)):
            try:
                value = float(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        self.french_cleat_kind = str(self.q.value("french_cleat_kind", "rail"))
        if self.french_cleat_kind not in french_cleat.KINDS:
            self.french_cleat_kind = "rail"
        self.french_cleat_screw = str(self.q.value("french_cleat_screw", french_cleat.SCREW_DEFAULT))
        if self.french_cleat_screw not in french_cleat.SCREWS:
            self.french_cleat_screw = french_cleat.SCREW_DEFAULT
        for key, default, choices in (
                ("bearing_block_bearing", bearing_block.BEARING, bearing_block.BEARINGS),
                ("bearing_block_fit", bearing_block.FIT, bearing_block.FITS),
                ("bearing_block_kind", bearing_block.KIND, bearing_block.KINDS),
                ("bearing_block_screw", bearing_block.SCREW, bearing_block.SCREWS)):
            value = str(self.q.value(key, default))
            setattr(self, key, value if value in choices else default)
        self.bearing_block_slots = self._bool("bearing_block_slots", False)
        for key, default, lo, hi in (
                ("phone_stand_width", 70.0, phone_stand.WIDTH_MIN, phone_stand.WIDTH_MAX),
                ("phone_stand_angle", 65.0, phone_stand.ANGLE_MIN, phone_stand.ANGLE_MAX),
                ("phone_stand_back", 90.0, phone_stand.BACK_MIN, phone_stand.BACK_MAX),
                ("phone_stand_device", 11.0, phone_stand.DEVICE_MIN, phone_stand.DEVICE_MAX),
                ("phone_stand_lip", 10.0, phone_stand.LIP_MIN, phone_stand.LIP_MAX)):
            try:
                value = float(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        self.phone_stand_cable = self._bool("phone_stand_cable", True)
        for key, default, lo, hi in (
                ("spool_adapter_hub", 53.0, spool_adapter.HUB_MIN, spool_adapter.HUB_MAX),
                ("spool_adapter_depth", 12.0, spool_adapter.DEPTH_MIN, spool_adapter.DEPTH_MAX),
                ("spool_adapter_lip", 4.0, spool_adapter.LIP_MIN, spool_adapter.LIP_MAX),
                ("spool_adapter_rod", 8.0, spool_adapter.ROD_MIN, spool_adapter.ROD_MAX)):
            try:
                value = float(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        try:
            spokes = int(self.q.value("spool_adapter_spokes", 5))
        except (TypeError, ValueError):
            spokes = 5
        self.spool_adapter_spokes = max(0, min(spool_adapter.SPOKES_MAX, spokes))
        self.spool_adapter_bearing = self._bool("spool_adapter_bearing", False)
        for key, default, lo, hi in (
                ("pulley_width", 6.0, pulley.BELT_MIN, pulley.BELT_MAX),
                ("pulley_clearance", pulley.CLEAR_DEFAULT, 0.0, pulley.CLEAR_MAX),
                ("pulley_flange", 1.0, pulley.FLANGE_MIN, pulley.FLANGE_MAX),
                ("pulley_hub_d", 16.0, pulley.HUB_MIN, pulley.HUB_MAX),
                ("pulley_hub_h", 10.0, pulley.HUBH_MIN, pulley.HUBH_MAX),
                ("pulley_bore", 5.0, 0.0, 30.0),
                ("pulley_flat", 0.0, 0.0, 10.0)):
            try:
                value = float(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        try:
            teeth = int(self.q.value("pulley_teeth", 20))
        except (TypeError, ValueError):
            teeth = 20
        self.pulley_teeth = max(pulley.TEETH_MIN, min(pulley.TEETH_MAX, teeth))
        self.pulley_profile = str(self.q.value("pulley_profile", "gt2"))
        if self.pulley_profile not in pulley.PROFILES:
            self.pulley_profile = "gt2"
        self.pulley_flanges = str(self.q.value("pulley_flanges", "both"))
        if self.pulley_flanges not in pulley.FLANGES:
            self.pulley_flanges = "both"
        self.pulley_idler = self._bool("pulley_idler", False)
        self.pulley_hub = self._bool("pulley_hub", True)
        self.pulley_nut = self._bool("pulley_nut", True)
        self.pulley_bearing = self._bool("pulley_bearing", True)
        for key, default, lo, hi in (
                ("cable_gland_cable", 6.0, cable_gland.CABLE_MIN, cable_gland.CABLE_MAX),
                ("cable_gland_wall", cable_gland.WALL_DEFAULT, cable_gland.WALL_MIN,
                 cable_gland.WALL_MAX),
                ("cable_gland_squeeze", cable_gland.SQUEEZE_DEFAULT, cable_gland.SQUEEZE_MIN,
                 cable_gland.SQUEEZE_MAX)):
            try:
                value = float(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        self.cable_gland_size = str(self.q.value("cable_gland_size", "")).strip().upper()
        if self.cable_gland_size and self.cable_gland_size not in cable_gland.RANGE_LO:
            self.cable_gland_size = ""
        try:
            fingers = int(self.q.value("cable_gland_fingers", cable_gland.FINGERS_MAX))
        except (TypeError, ValueError):
            fingers = cable_gland.FINGERS_MAX
        self.cable_gland_fingers = max(cable_gland.FINGERS_MIN,
                                       min(cable_gland.FINGERS_MAX, fingers))
        self.cable_gland_seal = self._bool("cable_gland_seal", True)
        for key, default, lo, hi in (
                ("planetary_ratio", planetary.RATIO_DEFAULT, planetary.RATIO_MIN,
                 planetary.RATIO_MAX),
                ("planetary_module", planetary.MODULE_DEFAULT, planetary.MODULE_MIN,
                 planetary.MODULE_MAX),
                ("planetary_width", planetary.WIDTH_DEFAULT, planetary.WIDTH_MIN,
                 planetary.WIDTH_MAX),
                ("planetary_shaft", planetary.SHAFT_DEFAULT, planetary.SHAFT_MIN,
                 planetary.SHAFT_MAX)):
            try:
                value = float(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        try:
            planets = int(self.q.value("planetary_planets", 3))
        except (TypeError, ValueError):
            planets = 3
        self.planetary_planets = max(planetary.PLANETS_MIN, min(planetary.PLANETS_MAX, planets))
        try:
            stages = int(self.q.value("planetary_stages", 1))
        except (TypeError, ValueError):
            stages = 1
        self.planetary_stages = stages if stages in planetary.STAGES else 1
        self.planetary_input = str(self.q.value("planetary_input", planetary.INPUT_ROUND))
        if self.planetary_input not in planetary.INPUTS:
            self.planetary_input = planetary.INPUT_ROUND
        self.planetary_output = str(self.q.value("planetary_output", planetary.OUTPUT_STUB))
        if self.planetary_output not in planetary.OUTPUTS:
            self.planetary_output = planetary.OUTPUT_STUB
        for key, default, lo, hi in (
                ("drawer_organizer_length", 200.0, drawer_organizer.LENGTH_MIN,
                 drawer_organizer.LENGTH_MAX),
                ("drawer_organizer_width", 150.0, drawer_organizer.WIDTH_MIN,
                 drawer_organizer.WIDTH_MAX),
                ("drawer_organizer_height", 50.0, drawer_organizer.HEIGHT_MIN,
                 drawer_organizer.HEIGHT_MAX),
                ("drawer_organizer_clearance", 1.0, drawer_organizer.CLEAR_MIN,
                 drawer_organizer.CLEAR_MAX),
                ("drawer_organizer_wall", 1.6, drawer_organizer.WALL_MIN, drawer_organizer.WALL_MAX),
                ("drawer_organizer_floor", 1.2, drawer_organizer.FLOOR_MIN,
                 drawer_organizer.FLOOR_MAX),
                ("drawer_organizer_radius", 4.0, drawer_organizer.RADIUS_MIN,
                 drawer_organizer.RADIUS_MAX)):
            try:
                value = float(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        for key, default, lo, hi in (
                ("drawer_organizer_cols", 3, drawer_organizer.COLS_MIN, drawer_organizer.COLS_MAX),
                ("drawer_organizer_rows", 2, drawer_organizer.ROWS_MIN, drawer_organizer.ROWS_MAX)):
            try:
                value = int(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        self.drawer_organizer_finger = self._bool("drawer_organizer_finger", True)
        for key, default, lo, hi in (
                ("plant_pot_diameter", 100.0, plant_pot.D_MIN, plant_pot.D_MAX),
                ("plant_pot_height", 90.0, plant_pot.HEIGHT_MIN, plant_pot.HEIGHT_MAX),
                ("plant_pot_taper", 75.0, plant_pot.TAPER_MIN, plant_pot.TAPER_MAX),
                ("plant_pot_wall", 2.0, plant_pot.WALL_MIN, plant_pot.WALL_MAX)):
            try:
                value = float(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        try:
            holes = int(self.q.value("plant_pot_holes", 5))
        except (TypeError, ValueError):
            holes = 5
        self.plant_pot_holes = max(plant_pot.HOLES_MIN, min(plant_pot.HOLES_MAX, holes))
        self.plant_pot_shape = str(self.q.value("plant_pot_shape", plant_pot.POT_SHAPES[0]))
        if self.plant_pot_shape not in plant_pot.POT_SHAPES:
            self.plant_pot_shape = plant_pot.POT_SHAPES[0]
        self.plant_pot_saucer = self._bool("plant_pot_saucer", True)
        for key, default, lo, hi in (
                ("lamp_shade_height", 140.0, lamp_shade.HEIGHT_MIN, lamp_shade.HEIGHT_MAX),
                ("lamp_shade_diameter", 160.0, lamp_shade.D_MIN, lamp_shade.D_MAX),
                ("lamp_shade_wall", 2.0, lamp_shade.WALL_MIN, lamp_shade.WALL_MAX),
                ("lamp_shade_depth", 3.0, lamp_shade.DEPTH_MIN, lamp_shade.DEPTH_MAX),
                ("lamp_shade_twist", 0.0, lamp_shade.TWIST_MIN, lamp_shade.TWIST_MAX),
                ("lamp_shade_hole", 40.0, lamp_shade.HOLE_MIN, lamp_shade.HOLE_MAX),
                ("lamp_shade_clearance", lamp_shade.CLEARANCE_DEFAULT, lamp_shade.CLEAR_MIN,
                 lamp_shade.CLEAR_MAX),
                ("lamp_shade_lip", lamp_shade.LIP_DEFAULT, lamp_shade.LIP_MIN,
                 lamp_shade.LIP_MAX)):
            try:
                value = float(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        for key, default, lo, hi in (
                ("lamp_shade_ribs", 24, lamp_shade.RIBS_MIN, lamp_shade.RIBS_MAX),
                ("lamp_shade_facets", 12, lamp_shade.FACETS_MIN, lamp_shade.FACETS_MAX),
                ("lamp_shade_spokes", 4, lamp_shade.SPOKES_MIN, lamp_shade.SPOKES_MAX)):
            try:
                value = int(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        for key, default, allowed in (
                ("lamp_shade_preset", lamp_shade.PRESETS[0], lamp_shade.PRESETS),
                ("lamp_shade_pattern", lamp_shade.PATTERNS[0], lamp_shade.PATTERNS),
                ("lamp_shade_rib_profile", lamp_shade.RIB_PROFILES[0], lamp_shade.RIB_PROFILES),
                ("lamp_shade_socket", lamp_shade.SOCKETS[0][1],
                 tuple(kind for _label, kind, _b in lamp_shade.SOCKETS))):
            value = str(self.q.value(key, default) or default)
            setattr(self, key, value if value in allowed else default)
        # the drawn profile: one "height:diameter" pair per point (lamp_shade.points_text)
        self.lamp_shade_points = str(self.q.value("lamp_shade_points", "") or "")
        for key, default, lo, hi in (
                ("cable_winder_length", 80.0, cable_winder.LENGTH_MIN, cable_winder.LENGTH_MAX),
                ("cable_winder_width", 40.0, cable_winder.WIDTH_MIN, cable_winder.WIDTH_MAX),
                ("cable_winder_thickness", 3.0, cable_winder.THICKNESS_MIN,
                 cable_winder.THICKNESS_MAX),
                ("cable_winder_slot", 10.0, cable_winder.SLOT_MIN, cable_winder.SLOT_MAX),
                ("cable_winder_depth", 15.0, cable_winder.DEPTH_MIN, cable_winder.DEPTH_MAX)):
            try:
                value = float(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        self.cable_winder_keyhole = self._bool("cable_winder_keyhole", True)
        self.cable_winder_label = str(self.q.value("cable_winder_label", "") or "")
        for key, default, lo, hi in (
                ("lithophane_width", 100.0, lithophane.WIDTH_MIN, lithophane.WIDTH_MAX),
                ("lithophane_thin", 0.8, lithophane.THIN_MIN, lithophane.THIN_MAX),
                ("lithophane_thick", 3.0, lithophane.THICK_MIN, lithophane.THICK_MAX),
                ("lithophane_border", 3.0, lithophane.BORDER_MIN, lithophane.BORDER_MAX),
                ("lithophane_pixel", 0.2, lithophane.PIXEL_MIN, lithophane.PIXEL_MAX)):
            try:
                value = float(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        self.lithophane_invert = self._bool("lithophane_invert", False)
        self.lithophane_image = str(self.q.value("lithophane_image", "") or "")
        for key, default, lo, hi in (
                ("screw_jar_diameter", 60.0, screw_jar.D_MIN, screw_jar.D_MAX),
                ("screw_jar_height", 60.0, screw_jar.HEIGHT_MIN, screw_jar.HEIGHT_MAX),
                ("screw_jar_wall", 2.0, screw_jar.WALL_MIN, screw_jar.WALL_MAX),
                ("screw_jar_pitch", 3.0, screw_jar.PITCH_MIN, screw_jar.PITCH_MAX),
                ("screw_jar_thread_len", 10.0, screw_jar.THREAD_MIN, screw_jar.THREAD_MAX),
                ("screw_jar_clearance", 0.3, screw_jar.CLEARANCE_MIN, screw_jar.CLEARANCE_MAX)):
            try:
                value = float(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        try:
            grip = int(self.q.value("screw_jar_grip", 24))
        except (TypeError, ValueError):
            grip = 24
        self.screw_jar_grip = max(0, min(screw_jar.GRIP_MAX, grip))
        self.hex_key_holder_sizes = str(self.q.value("hex_key_holder_sizes",
                                                     hex_key_holder.SIZES_TEXT) or "")
        for key, default, lo, hi in (
                ("hex_key_holder_clearance", 0.3, hex_key_holder.CLEARANCE_MIN,
                 hex_key_holder.CLEARANCE_MAX),
                ("hex_key_holder_depth", 12.0, hex_key_holder.DEPTH_MIN,
                 hex_key_holder.DEPTH_MAX),
                ("hex_key_holder_gap", 3.0, hex_key_holder.GAP_MIN, hex_key_holder.GAP_MAX),
                ("hex_key_holder_margin", 4.0, hex_key_holder.MARGIN_MIN,
                 hex_key_holder.MARGIN_MAX)):
            try:
                value = float(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        self.hex_key_holder_steps = self._bool("hex_key_holder_steps", True)
        self.hex_key_holder_labels = self._bool("hex_key_holder_labels", True)
        for key, default, lo, hi in (
                ("bag_clip_length", 100.0, bag_clip.LENGTH_MIN, bag_clip.LENGTH_MAX),
                ("bag_clip_arm", 5.0, bag_clip.ARM_MIN, bag_clip.ARM_MAX),
                ("bag_clip_thickness", 6.0, bag_clip.THICKNESS_MIN, bag_clip.THICKNESS_MAX),
                ("bag_clip_gap", 1.0, bag_clip.GAP_MIN, bag_clip.GAP_MAX),
                ("bag_clip_loop", 4.0, bag_clip.LOOP_MIN, bag_clip.LOOP_MAX)):
            try:
                value = float(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        self.bag_clip_teeth = self._bool("bag_clip_teeth", True)
        self.coaster_shape = str(self.q.value("coaster_shape", coaster.SHAPES[0]))
        if self.coaster_shape not in coaster.SHAPES:
            self.coaster_shape = coaster.SHAPES[0]
        self.coaster_pattern = str(self.q.value("coaster_pattern", coaster.PATTERNS[0]))
        if self.coaster_pattern not in coaster.PATTERNS:
            self.coaster_pattern = coaster.PATTERNS[0]
        for key, default, lo, hi in (
                ("coaster_size", 95.0, coaster.SIZE_MIN, coaster.SIZE_MAX),
                ("coaster_thickness", 4.0, coaster.THICKNESS_MIN, coaster.THICKNESS_MAX),
                ("coaster_rim", 1.5, coaster.RIM_MIN, coaster.RIM_MAX)):
            try:
                value = float(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        self.cookie_cutter_source = str(self.q.value("cookie_cutter_source",
                                                     cookie_cutter.DEFAULT_SOURCE))
        if self.cookie_cutter_source not in cookie_cutter.SOURCES:
            self.cookie_cutter_source = cookie_cutter.DEFAULT_SOURCE
        self.cookie_cutter_text = str(self.q.value("cookie_cutter_text", "Volura") or "")
        self.cookie_cutter_family = str(self.q.value("cookie_cutter_family", "") or "")
        self.cookie_cutter_bold = self._bool("cookie_cutter_bold", False)
        self.cookie_cutter_file = str(self.q.value("cookie_cutter_file", "") or "")
        self.cookie_cutter_edge = self._bool("cookie_cutter_edge", True)
        self.cookie_cutter_stamp = self._bool("cookie_cutter_stamp", False)
        for key, default, lo, hi in (
                ("cookie_cutter_width", 70.0, cookie_cutter.WIDTH_MIN, cookie_cutter.WIDTH_MAX),
                ("cookie_cutter_wall", 0.8, cookie_cutter.WALL_MIN, cookie_cutter.WALL_MAX),
                ("cookie_cutter_height", 15.0, cookie_cutter.HEIGHT_MIN,
                 cookie_cutter.HEIGHT_MAX),
                ("cookie_cutter_flange", 4.0, cookie_cutter.FLANGE_MIN,
                 cookie_cutter.FLANGE_MAX),
                ("cookie_cutter_flange_thickness", 2.0, cookie_cutter.RIM_MIN,
                 cookie_cutter.RIM_MAX)):
            try:
                value = float(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        self.tool_insert_source = str(self.q.value("tool_insert_source",
                                                   tool_insert.DEFAULT_SOURCE))
        if self.tool_insert_source not in tool_insert.SOURCES:
            self.tool_insert_source = tool_insert.DEFAULT_SOURCE
        self.tool_insert_kind = str(self.q.value("tool_insert_kind", tool_insert.KINDS[0]))
        if self.tool_insert_kind not in tool_insert.KINDS:
            self.tool_insert_kind = tool_insert.KINDS[0]
        self.tool_insert_file = str(self.q.value("tool_insert_file", "") or "")
        self.tool_insert_notches = self._bool("tool_insert_notches", True)
        self.tool_insert_magnets = self._bool("tool_insert_magnets", False)
        for key, default, lo, hi in (
                ("tool_insert_cols", 2, gridfinity.COLS_MIN, gridfinity.COLS_MAX),
                ("tool_insert_rows", 1, gridfinity.COLS_MIN, gridfinity.COLS_MAX),
                ("tool_insert_units", 4, gridfinity.UNITS_MIN, gridfinity.UNITS_MAX)):
            try:
                value = int(float(self.q.value(key, default)))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        for key, default, lo, hi in (
                ("tool_insert_length", 200.0, drawer_organizer.LENGTH_MIN,
                 drawer_organizer.LENGTH_MAX),
                ("tool_insert_width", 150.0, drawer_organizer.WIDTH_MIN,
                 drawer_organizer.WIDTH_MAX),
                ("tool_insert_height", 30.0, drawer_organizer.HEIGHT_MIN,
                 drawer_organizer.HEIGHT_MAX),
                ("tool_insert_clearance", 1.0, tool_insert.CLEAR_MIN, tool_insert.CLEAR_MAX),
                ("tool_insert_depth", 15.0, tool_insert.DEPTH_MIN, tool_insert.DEPTH_MAX),
                ("tool_insert_scale", 1.0, tool_insert.SCALE_MIN, tool_insert.SCALE_MAX)):
            try:
                value = float(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        self.photo_trace_paper = str(self.q.value("photo_trace_paper", next(iter(photo_trace.PAPERS))))
        if self.photo_trace_paper not in photo_trace.PAPERS:
            self.photo_trace_paper = next(iter(photo_trace.PAPERS))
        self.photo_trace_auto = self._bool("photo_trace_auto", True)
        for key, default, lo, hi in (
                ("photo_trace_level", 0.5, 0.0, 1.0),
                ("photo_trace_clearance", 1.0, 0.0, 5.0),
                ("photo_trace_simplify", photo_trace.SIMPLIFY, 0.1, 2.0),
                ("photo_trace_min_area", photo_trace.MIN_AREA, 0.0, 10000.0)):
            try:
                value = float(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        # View > Bed Photo: the corners of the bed in the photo of the laser bed, as
        # fractions of the photo - so a photo of another resolution from the same fixed
        # camera still fits - the bed size they straighten it to, and whether the photo
        # is shown under the worksheet (volura/bed_photo.py)
        self.bed_photo_corners = str(self.q.value("bed_photo_corners", "") or "")
        for key, default in (("bed_photo_w", 400.0), ("bed_photo_h", 300.0)):
            try:
                value = float(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(50.0, min(2000.0, value)))
        self.bed_photo_show = self._bool("bed_photo_show", False)
        self.filament_clip_filament = str(
            self.q.value("filament_clip_filament", filament_clip.FILAMENTS[0]))
        if self.filament_clip_filament not in filament_clip.FILAMENTS:
            self.filament_clip_filament = filament_clip.FILAMENTS[0]
        for key, default, lo, hi in (
                ("filament_clip_flange", 2.5, filament_clip.FLANGE_MIN, filament_clip.FLANGE_MAX),
                ("filament_clip_thickness", 5.0, filament_clip.THICKNESS_MIN,
                 filament_clip.THICKNESS_MAX)):
            try:
                value = float(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        try:
            value = int(self.q.value("filament_clip_count", filament_clip.COUNT_MIN))
        except (TypeError, ValueError):
            value = filament_clip.COUNT_MIN
        self.filament_clip_count = max(filament_clip.COUNT_MIN,
                                       min(filament_clip.COUNT_MAX, value))
        self.plant_label_text = str(self.q.value("plant_label_text", "Basil") or "")
        for key, default, lo, hi in (
                ("plant_label_width", 60.0, plant_label.WIDTH_MIN, plant_label.WIDTH_MAX),
                ("plant_label_head", 20.0, plant_label.HEAD_MIN, plant_label.HEAD_MAX),
                ("plant_label_stake", 80.0, plant_label.STAKE_MIN, plant_label.STAKE_MAX),
                ("plant_label_thickness", 2.4, plant_label.THICKNESS_MIN,
                 plant_label.THICKNESS_MAX),
                ("plant_label_raised", 0.8, plant_label.RAISED_MIN, plant_label.RAISED_MAX)):
            try:
                value = float(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        for key, default, lo, hi in (
                ("desk_hook_desk", 25.0, desk_hook.DESK_MIN, desk_hook.DESK_MAX),
                ("desk_hook_grip", 40.0, desk_hook.GRIP_MIN, desk_hook.GRIP_MAX),
                ("desk_hook_drop", 50.0, desk_hook.DROP_MIN, desk_hook.DROP_MAX),
                ("desk_hook_hook", 30.0, desk_hook.HOOK_MIN, desk_hook.HOOK_MAX),
                ("desk_hook_wall", 6.0, desk_hook.WALL_MIN, desk_hook.WALL_MAX),
                ("desk_hook_width", 25.0, desk_hook.WIDTH_MIN, desk_hook.WIDTH_MAX)):
            try:
                value = float(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        for key, default, lo, hi in (
                ("door_wedge_length", 120.0, door_wedge.LENGTH_MIN, door_wedge.LENGTH_MAX),
                ("door_wedge_height", 25.0, door_wedge.HEIGHT_MIN, door_wedge.HEIGHT_MAX),
                ("door_wedge_tip", 2.0, door_wedge.TIP_MIN, door_wedge.TIP_MAX),
                ("door_wedge_width", 35.0, door_wedge.WIDTH_MIN, door_wedge.WIDTH_MAX)):
            try:
                value = float(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        self.door_wedge_ridges = self._bool("door_wedge_ridges", True)
        self.door_wedge_hole = self._bool("door_wedge_hole", True)
        for key, default, lo, hi in (
                ("soap_dish_length", 110.0, soap_dish.LENGTH_MIN, soap_dish.LENGTH_MAX),
                ("soap_dish_width", 75.0, soap_dish.WIDTH_MIN, soap_dish.WIDTH_MAX),
                ("soap_dish_rim", 15.0, soap_dish.RIM_MIN, soap_dish.RIM_MAX),
                ("soap_dish_wall", 2.4, soap_dish.WALL_MIN, soap_dish.WALL_MAX)):
            try:
                value = float(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        try:
            ribs = int(self.q.value("soap_dish_ribs", 7))
        except (TypeError, ValueError):
            ribs = 7
        self.soap_dish_ribs = max(soap_dish.RIBS_MIN, min(soap_dish.RIBS_MAX, ribs))
        for key, default, lo, hi in (
                ("pen_cup_diameter", 75.0, pen_cup.DIAMETER_MIN, pen_cup.DIAMETER_MAX),
                ("pen_cup_height", 100.0, pen_cup.HEIGHT_MIN, pen_cup.HEIGHT_MAX),
                ("pen_cup_wall", 2.4, pen_cup.WALL_MIN, pen_cup.WALL_MAX),
                ("pen_cup_floor", 2.4, pen_cup.FLOOR_MIN, pen_cup.FLOOR_MAX)):
            try:
                value = float(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        try:
            columns = int(self.q.value("pen_cup_columns", 12))
        except (TypeError, ValueError):
            columns = 12
        self.pen_cup_columns = max(pen_cup.COLUMNS_MIN, min(pen_cup.COLUMNS_MAX, columns))
        self.pen_cup_windows = self._bool("pen_cup_windows", True)
        for key, default, lo, hi in (
                ("kaleidoscope_mirror_w", 30.0, kaleidoscope.MIRROR_W_MIN, kaleidoscope.MIRROR_W_MAX),
                ("kaleidoscope_length", 150.0, kaleidoscope.LENGTH_MIN, kaleidoscope.LENGTH_MAX),
                ("kaleidoscope_mirror_t", 2.0, kaleidoscope.MIRROR_T_MIN,
                 kaleidoscope.MIRROR_T_MAX),
                ("kaleidoscope_wall", 2.0, kaleidoscope.WALL_MIN, kaleidoscope.WALL_MAX),
                ("kaleidoscope_fit", 0.3, kaleidoscope.FIT_MIN, kaleidoscope.FIT_MAX)):
            try:
                value = float(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        try:
            mirrors = int(self.q.value("kaleidoscope_mirrors", 3))
        except (TypeError, ValueError):
            mirrors = 3
        self.kaleidoscope_mirrors = 4 if mirrors == 4 else 3
        for key, default, lo, hi in (
                ("wind_meter_cup", 50.0, wind_meter.CUP_MIN, wind_meter.CUP_MAX),
                ("wind_meter_arm", 70.0, wind_meter.ARM_MIN, wind_meter.ARM_MAX),
                ("wind_meter_wall", 1.6, wind_meter.WALL_MIN, wind_meter.WALL_MAX),
                ("wind_meter_magnet_d", 6.0, 0.0, wind_meter.MAGNET_D_MAX),
                ("wind_meter_magnet_h", 3.0, 0.0, wind_meter.MAGNET_H_MAX)):
            try:
                value = float(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        try:
            cups = int(self.q.value("wind_meter_cups", 3))
        except (TypeError, ValueError):
            cups = 3
        self.wind_meter_cups = max(wind_meter.CUPS_MIN, min(wind_meter.CUPS_MAX, cups))
        for key, default, lo, hi in (
                ("cable_comb_cable", 6.0, cable_comb.CABLE_MIN, cable_comb.CABLE_MAX),
                ("cable_comb_thickness", 4.0, cable_comb.THICKNESS_MIN, cable_comb.THICKNESS_MAX),
                ("cable_comb_snap", 0.75, cable_comb.SNAP_MIN, cable_comb.SNAP_MAX)):
            try:
                value = float(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        try:
            cables = int(self.q.value("cable_comb_cables", 6))
        except (TypeError, ValueError):
            cables = 6
        self.cable_comb_cables = max(cable_comb.CABLES_MIN, min(cable_comb.CABLES_MAX, cables))
        for key, default, lo, hi in (
                ("peg_cols", pegboard.COLS_DEFAULT, pegboard.COLS_MIN, pegboard.COLS_MAX),
                ("peg_rows", pegboard.ROWS_DEFAULT, pegboard.ROWS_MIN, pegboard.ROWS_MAX)):
            try:
                value = int(self.q.value(key, default))
            except (TypeError, ValueError):
                value = default
            setattr(self, key, max(lo, min(hi, value)))
        self.grid_magnets = self._bool("grid_magnets", False)
        self.grid_scoop = self._bool("grid_scoop", False)
        self.grid_label = self._bool("grid_label", False)
        self.rack_screw = str(self.q.value("rack_screw", "M4"))
        if self.rack_screw not in bin_rack.SCREWS:
            self.rack_screw = "M4"
        try:
            self.tab_count = int(float(self.q.value("tab_count", 4)))
        except (TypeError, ValueError):
            self.tab_count = 4
        self.tab_count = max(1, min(20, self.tab_count))
        try:
            self.tab_width = float(self.q.value("tab_width", 1.0))
        except (TypeError, ValueError):
            self.tab_width = 1.0
        self.tab_width = max(0.2, min(20.0, self.tab_width))
        self.tab_outer_only = self._bool("tab_outer_only", True)
        try:
            self.tiling_tile_w = float(self.q.value("tiling_tile_w", 0.0))
        except (TypeError, ValueError):
            self.tiling_tile_w = 0.0
        try:
            self.tiling_tile_h = float(self.q.value("tiling_tile_h", 0.0))
        except (TypeError, ValueError):
            self.tiling_tile_h = 0.0
        try:
            self.tiling_margin = float(self.q.value("tiling_margin", 5.0))
        except (TypeError, ValueError):
            self.tiling_margin = 5.0
        self.tiling_margin = max(0.0, min(500.0, self.tiling_margin))
        self.tiling_joint = str(self.q.value("tiling_joint", "dovetail"))
        if self.tiling_joint not in tiling.JOINTS:
            self.tiling_joint = "dovetail"
        try:
            self.tiling_joint_size = float(self.q.value("tiling_joint_size",
                                                        tiling.DEFAULT_SIZE))
        except (TypeError, ValueError):
            self.tiling_joint_size = tiling.DEFAULT_SIZE
        self.tiling_joint_size = max(tiling.SIZE_MIN, min(tiling.SIZE_MAX,
                                                          self.tiling_joint_size))
        try:
            self.tiling_fit = float(self.q.value("tiling_fit", 0.1))
        except (TypeError, ValueError):
            self.tiling_fit = 0.1
        self.tiling_fit = max(0.0, min(0.5, self.tiling_fit))
        self.tiling_labels = self._bool("tiling_labels", True)
        try:
            self.stencil_bridge = float(self.q.value("stencil_bridge", 1.5))
        except (TypeError, ValueError):
            self.stencil_bridge = 1.5
        self.stencil_bridge = max(stencil.BRIDGE_MIN, min(stencil.BRIDGE_MAX, self.stencil_bridge))
        try:
            self.stencil_count = int(float(self.q.value("stencil_count", 2)))
        except (TypeError, ValueError):
            self.stencil_count = 2
        self.stencil_count = max(stencil.COUNT_MIN, min(stencil.COUNT_MAX, self.stencil_count))
        try:
            self.stencil_angle = float(self.q.value("stencil_angle", 90.0))
        except (TypeError, ValueError):
            self.stencil_angle = 90.0
        self.stencil_angle = max(0.0, min(180.0, self.stencil_angle))
        try:
            self.stencil_min_island = float(self.q.value("stencil_min_island", 1.0))
        except (TypeError, ValueError):
            self.stencil_min_island = 1.0
        self.stencil_min_island = max(0.0, min(stencil.ISLAND_MAX, self.stencil_min_island))
        # the edge-lit sign on the worksheet
        try:
            self.edgelit_margin = float(self.q.value("edgelit_margin", edge_lit.MARGIN))
        except (TypeError, ValueError):
            self.edgelit_margin = edge_lit.MARGIN
        self.edgelit_margin = max(0.5, min(100.0, self.edgelit_margin))
        self.edgelit_shape = str(self.q.value("edgelit_shape", "rect"))
        if self.edgelit_shape not in ("rect", "contour"):
            self.edgelit_shape = "rect"
        try:
            self.edgelit_radius = float(self.q.value("edgelit_radius", edge_lit.RADIUS))
        except (TypeError, ValueError):
            self.edgelit_radius = edge_lit.RADIUS
        self.edgelit_radius = max(0.0, min(100.0, self.edgelit_radius))
        self.edgelit_mirror = self._bool("edgelit_mirror", True)
        try:
            self.edgelit_acrylic = float(self.q.value("edgelit_acrylic", 3.0))
        except (TypeError, ValueError):
            self.edgelit_acrylic = 3.0
        self.edgelit_acrylic = max(edge_lit.ACRYLIC_MIN, min(edge_lit.ACRYLIC_MAX,
                                                            self.edgelit_acrylic))
        try:
            self.edgelit_sheet = float(self.q.value("edgelit_sheet", 3.0))
        except (TypeError, ValueError):
            self.edgelit_sheet = 3.0
        self.edgelit_sheet = max(edge_lit.SHEET_MIN, min(edge_lit.SHEET_MAX,
                                                        self.edgelit_sheet))
        try:
            self.edgelit_led_w = float(self.q.value("edgelit_led_w", edge_lit.LED_W))
        except (TypeError, ValueError):
            self.edgelit_led_w = edge_lit.LED_W
        self.edgelit_led_w = max(1.0, min(100.0, self.edgelit_led_w))
        try:
            self.edgelit_led_h = float(self.q.value("edgelit_led_h", edge_lit.LED_H))
        except (TypeError, ValueError):
            self.edgelit_led_h = edge_lit.LED_H
        self.edgelit_led_h = max(0.5, min(50.0, self.edgelit_led_h))
        try:
            self.edgelit_cable = float(self.q.value("edgelit_cable", edge_lit.CABLE_D))
        except (TypeError, ValueError):
            self.edgelit_cable = edge_lit.CABLE_D
        self.edgelit_cable = max(edge_lit.CABLE_MIN, min(edge_lit.CABLE_MAX,
                                                        self.edgelit_cable))
        try:
            self.stamp_margin = float(self.q.value("stamp_margin", 3.0))
        except (TypeError, ValueError):
            self.stamp_margin = 3.0
        self.stamp_margin = max(stamp.MARGIN_MIN, min(stamp.MARGIN_MAX, self.stamp_margin))
        self.stamp_shape = str(self.q.value("stamp_shape", "rect"))
        if self.stamp_shape not in stamp.SHAPES:
            self.stamp_shape = "rect"
        try:
            self.stamp_radius = float(self.q.value("stamp_radius", 2.0))
        except (TypeError, ValueError):
            self.stamp_radius = 2.0
        self.stamp_radius = max(stamp.CORNER_MIN, min(stamp.CORNER_MAX, self.stamp_radius))
        self.stamp_mirror = self._bool("stamp_mirror", True)
        try:
            self.stamp_shoulder = float(self.q.value("stamp_shoulder", 0.8))
        except (TypeError, ValueError):
            self.stamp_shoulder = 0.8
        self.stamp_shoulder = max(stamp.SHOULDER_MIN, min(stamp.SHOULDER_MAX, self.stamp_shoulder))
        try:
            self.stamp_steps = int(float(self.q.value("stamp_steps", 4)))
        except (TypeError, ValueError):
            self.stamp_steps = 4
        self.stamp_steps = max(stamp.STEPS_MIN, min(stamp.STEPS_MAX, self.stamp_steps))
        try:
            self.stamp_power = int(float(self.q.value("stamp_power", 100)))
        except (TypeError, ValueError):
            self.stamp_power = 100
        self.stamp_power = max(stamp.POWER_MIN, min(stamp.POWER_MAX, self.stamp_power))
        try:
            self.printcut_offset = float(self.q.value("printcut_offset", 5.0))
        except (TypeError, ValueError):
            self.printcut_offset = 5.0
        self.printcut_offset = max(print_cut.OFFSET_MIN, min(print_cut.OFFSET_MAX,
                                                             self.printcut_offset))
        try:
            self.printcut_size = float(self.q.value("printcut_size", 5.0))
        except (TypeError, ValueError):
            self.printcut_size = 5.0
        self.printcut_size = max(print_cut.SIZE_MIN, min(print_cut.SIZE_MAX,
                                                         self.printcut_size))
        try:
            self.corner_radius = float(self.q.value("corner_radius", 2.0))
        except (TypeError, ValueError):
            self.corner_radius = 2.0
        self.corner_radius = max(0.1, min(100.0, self.corner_radius))
        try:
            # the default is the 1/8 inch end mill that is on most desktop mills
            self.dogbone_tool_d = float(self.q.value("dogbone_tool_d", 3.175))
        except (TypeError, ValueError):
            self.dogbone_tool_d = 3.175
        self.dogbone_tool_d = max(0.5, min(25.0, self.dogbone_tool_d))
        try:
            # the default is the 1/8 inch end mill that is on most desktop mills
            self.inlay_tool_d = float(self.q.value("inlay_tool_d", 3.175))
        except (TypeError, ValueError):
            self.inlay_tool_d = 3.175
        self.inlay_tool_d = max(0.5, min(12.7, self.inlay_tool_d))
        try:
            self.inlay_gap = float(self.q.value("inlay_gap", 0.1))
        except (TypeError, ValueError):
            self.inlay_gap = 0.1
        self.inlay_gap = max(0.0, min(0.5, self.inlay_gap))
        try:
            self.inlay_depth = float(self.q.value("inlay_depth", 3.0))
        except (TypeError, ValueError):
            self.inlay_depth = 3.0
        self.inlay_depth = max(0.5, min(20.0, self.inlay_depth))
        # the flat-pack joint on the worksheet: kind, edge, thickness, tab width, count, fit
        self.flatpack_kind = str(self.q.value("flatpack_kind", "tab"))
        if self.flatpack_kind not in flatpack.KINDS:
            self.flatpack_kind = "tab"
        self.flatpack_edge = str(self.q.value("flatpack_edge", ""))
        if self.flatpack_edge not in dict((name, name) for name, _x, _y in flatpack.EDGES):
            self.flatpack_edge = ""
        try:
            self.flatpack_t = float(self.q.value("flatpack_t", 0.0))
        except (TypeError, ValueError):
            self.flatpack_t = 0.0
        self.flatpack_t = max(0.0, min(flatpack.THICKNESS_MAX, self.flatpack_t))
        try:
            self.flatpack_tab_w = float(self.q.value("flatpack_tab_w", 0.0))
        except (TypeError, ValueError):
            self.flatpack_tab_w = 0.0
        self.flatpack_tab_w = max(0.0, min(200.0, self.flatpack_tab_w))
        try:
            self.flatpack_count = int(float(self.q.value("flatpack_count", 0)))
        except (TypeError, ValueError):
            self.flatpack_count = 0
        self.flatpack_count = max(0, min(20, self.flatpack_count))
        try:
            self.flatpack_fit = float(self.q.value("flatpack_fit", flatpack.FIT_DEFAULT))
        except (TypeError, ValueError):
            self.flatpack_fit = flatpack.FIT_DEFAULT
        self.flatpack_fit = max(flatpack.FIT_MIN, min(flatpack.FIT_MAX, self.flatpack_fit))
        self.recent = list(self.q.value("recent", []) or [])
        if isinstance(self.recent, str):
            self.recent = [self.recent]
        # the parts a maker keeps to make again in one click: one JSON string
        # (volura.part_favourites), edited by Draw > Parts > Favourites > Manage Favourites…
        self.part_favourites = part_favourites.load(
            self.q.value(part_favourites.SETTINGS_KEY, ""))
        # the printers a slice can go straight to: one line of JSON each (volura.printer_link)
        self.printers = []
        saved = self.q.value("printers", []) or []
        if isinstance(saved, str):
            saved = [saved]
        for line in saved:
            conn = printer_link.from_json(line)
            if conn is not None:
                self.printers.append(conn)
        # a word on the desktop when a print is done, stops or waits (volura.print_watch);
        # without a word of its own, a printer that is set up also gets those messages
        self.print_notifications = self._bool("print_notifications", bool(self.printers))
        # which of those printers Window > Printer Status looks at through their camera
        # (volura.printer_status): the name of every printer whose camera was on last time
        cameras = self.q.value("printer_cameras_on", []) or []
        if isinstance(cameras, str):
            cameras = [cameras]
        self.printer_cameras_on = [name for name in (str(one).strip() for one in cameras)
                                   if name]
        # the filament spools on the shelf: one line of JSON each, like the printers above
        # (volura.spools). `spool_for_slot` says which of them every filament slot of the
        # print preview comes off; a slot with no spool is an empty string there.
        self.spools = spools.from_lines(self.q.value("spools", []) or [])
        self.spool_for_slot = spools.slot_ids(self.q.value("spool_for_slot", []))
        # the Spoolman server whose spools stand beside the own ones (volura.spoolman); empty
        # says there is no such server, and the shelf is only what you put on it yourself
        self.spoolman_url = str(self.q.value("spoolman_url", "") or "")
        # every print Volura made, newest first (volura.print_history); Window > Print
        # History… shows them and sends the G-code of one of them to a printer again
        self.print_history = print_history.from_values(self.q.value("print_history", []) or [])
        # the prints that wait for a free printer, in the order they wait
        # (volura.print_queue); Window > Print Queue… shows them and starts them in turn
        self.print_queue = print_queue.from_values(self.q.value("print_queue", []) or [])
        # what the five calibration prints taught about every filament on every printer, one line
        # of JSON each, keyed by printer and filament (volura.calibrations). 3D Printing > Calibrate
        # Filament… fills these in, and File > Slice prints a filament with the numbers found for it
        self.calibrations = calibrations.from_lines(self.q.value("calibrations", []) or [])

    def _bool(self, key, default):
        v = self.q.value(key, default)
        return v in (True, "true", "1", 1)

    def _number(self, key, default, lo, hi):
        """A remembered number between `lo` and `hi`, the default when it is no number."""
        try:
            value = float(self.q.value(key, default))
        except (TypeError, ValueError):
            value = float(default)
        return max(float(lo), min(float(hi), value))

    def save(self):
        self.q.setValue("bed_size", list(self.bed_size))
        self.q.setValue("show_grid", self.show_grid)
        self.q.setValue("show_axes", self.show_axes)
        self.q.setValue("show_view_cube", self.show_view_cube)
        self.q.setValue("show_edges", self.show_edges)
        self.q.setValue("xray", self.xray)
        self.q.setValue("show_overhangs", self.show_overhangs)
        self.q.setValue("overhang_limit", self.overhang_limit)
        self.q.setValue("show_thin_walls", self.show_thin_walls)
        self.q.setValue("min_wall", self.min_wall)
        self.q.setValue("show_tight_fits", self.show_tight_fits)
        self.q.setValue("show_collisions", self.show_collisions)
        self.q.setValue("check_updates", self.check_updates)
        self.q.setValue("ask_simplify_import", self.ask_simplify_import)
        self.q.setValue("theme", self.theme)
        self.q.setValue("colour_blind", self.colour_blind)
        self.q.setValue("line_scale", self.line_scale)
        self.q.setValue("key_scheme", self.key_scheme)
        self.q.setValue("spacemouse", self.spacemouse)
        self.q.setValue("spacemouse_speed", self.spacemouse_speed)
        self.q.setValue("face_style", self.face_style)
        self.q.setValue("back_edges", self.back_edges)
        self.q.setValue("show_hidden", self.show_hidden)
        self.q.setValue("show_guides", self.show_guides)
        self.q.setValue("hide_rest", self.hide_rest)
        self.q.setValue("circle_segments", self.circle_segments)
        self.q.setValue("length_snap", self.length_snap)
        self.q.setValue("length_precision", self.length_precision)
        self.q.setValue("current_color", self.current_color)
        self.q.setValue("filament_material", self.filament_material)
        self.q.setValue("filament_density", self.filament_density)
        self.q.setValue("filament_diameter", self.filament_diameter)
        self.q.setValue("filament_price", self.filament_price)
        self.q.setValue("print_shell", self.print_shell)
        self.q.setValue("print_infill", self.print_infill)
        self.q.setValue("elephant_foot_size", self.elephant_foot_size)
        self.q.setValue("mouse_ear_diameter", self.mouse_ear_diameter)
        self.q.setValue("feeder_w", self.feeder_w)
        self.q.setValue("feeder_d", self.feeder_d)
        self.q.setValue("feeder_h", self.feeder_h)
        self.q.setValue("feeder_t", self.feeder_t)
        self.q.setValue("feeder_pitch", self.feeder_pitch)
        self.q.setValue("feeder_overhang", self.feeder_overhang)
        self.q.setValue("feeder_hopper", self.feeder_hopper)
        self.q.setValue("feeder_gap", self.feeder_gap)
        self.q.setValue("feeder_rim", self.feeder_rim)
        self.q.setValue("feeder_marks", self.feeder_marks)
        self.q.setValue("mouse_ear_height", self.mouse_ear_height)
        self.q.setValue("lattice_cell", self.lattice_cell)
        self.q.setValue("lattice_thickness", self.lattice_thickness)
        self.q.setValue("lattice_shell", self.lattice_shell)
        self.q.setValue("lattice_open_bottom", self.lattice_open_bottom)
        self.q.setValue("screw_hole_size", self.screw_hole_size)
        self.q.setValue("sliceform_selected", self.sliceform_selected)
        self.q.setValue("sliceform_nx", self.sliceform_nx)
        self.q.setValue("sliceform_ny", self.sliceform_ny)
        self.q.setValue("sliceform_t", self.sliceform_t)
        self.q.setValue("sliceform_clearance", self.sliceform_clearance)
        self.q.setValue("sliceform_numbers", self.sliceform_numbers)
        self.q.setValue("eggcrate_w", self.eggcrate_w)
        self.q.setValue("eggcrate_d", self.eggcrate_d)
        self.q.setValue("eggcrate_h", self.eggcrate_h)
        self.q.setValue("eggcrate_cols", self.eggcrate_cols)
        self.q.setValue("eggcrate_rows", self.eggcrate_rows)
        self.q.setValue("eggcrate_col_sizes", self.eggcrate_col_sizes)
        self.q.setValue("eggcrate_row_sizes", self.eggcrate_row_sizes)
        self.q.setValue("eggcrate_t", self.eggcrate_t)
        self.q.setValue("eggcrate_fit", self.eggcrate_fit)
        self.q.setValue("eggcrate_clearance", self.eggcrate_clearance)
        self.q.setValue("eggcrate_frame", self.eggcrate_frame)
        self.q.setValue("eggcrate_notch", self.eggcrate_notch)
        self.q.setValue("eggcrate_names", self.eggcrate_names)
        self.q.setValue("winerack_cols", self.winerack_cols)
        self.q.setValue("winerack_rows", self.winerack_rows)
        self.q.setValue("winerack_body_d", self.winerack_body_d)
        self.q.setValue("winerack_neck_d", self.winerack_neck_d)
        self.q.setValue("winerack_body_len", self.winerack_body_len)
        self.q.setValue("winerack_t", self.winerack_t)
        self.q.setValue("winerack_fit", self.winerack_fit)
        self.q.setValue("winerack_top", self.winerack_top)
        self.q.setValue("winerack_wall", self.winerack_wall)
        self.q.setValue("spicerack_cols", self.spicerack_cols)
        self.q.setValue("spicerack_rows", self.spicerack_rows)
        self.q.setValue("spicerack_jar_d", self.spicerack_jar_d)
        self.q.setValue("spicerack_jar_h", self.spicerack_jar_h)
        self.q.setValue("spicerack_t", self.spicerack_t)
        self.q.setValue("spicerack_rail", self.spicerack_rail)
        self.q.setValue("spicerack_style", self.spicerack_style)
        self.q.setValue("spicerack_wall", self.spicerack_wall)
        self.q.setValue("trebuchet_arm", self.trebuchet_arm)
        self.q.setValue("trebuchet_ratio", self.trebuchet_ratio)
        self.q.setValue("trebuchet_width", self.trebuchet_width)
        self.q.setValue("trebuchet_t", self.trebuchet_t)
        self.q.setValue("trebuchet_axle", self.trebuchet_axle)
        self.q.setValue("trebuchet_fit", self.trebuchet_fit)
        self.q.setValue("sundial_latitude", self.sundial_latitude)
        self.q.setValue("sundial_longitude", self.sundial_longitude)
        self.q.setValue("sundial_shape", self.sundial_shape)
        self.q.setValue("sundial_size", self.sundial_size)
        self.q.setValue("sundial_t", self.sundial_t)
        self.q.setValue("sundial_first", self.sundial_first)
        self.q.setValue("sundial_last", self.sundial_last)
        self.q.setValue("sundial_roman", self.sundial_roman)
        self.q.setValue("dollfurniture_kind", self.dollfurniture_kind)
        self.q.setValue("dollfurniture_scale", self.dollfurniture_scale)
        self.q.setValue("dollfurniture_t", self.dollfurniture_t)
        self.q.setValue("dollfurniture_fit", self.dollfurniture_fit)
        self.q.setValue("dicetower_w", self.dicetower_w)
        self.q.setValue("dicetower_d", self.dicetower_d)
        self.q.setValue("dicetower_h", self.dicetower_h)
        self.q.setValue("dicetower_t", self.dicetower_t)
        self.q.setValue("dicetower_baffles", self.dicetower_baffles)
        self.q.setValue("dicetower_angle", self.dicetower_angle)
        self.q.setValue("dicetower_exit_h", self.dicetower_exit_h)
        self.q.setValue("dicetower_tray", self.dicetower_tray)
        self.q.setValue("dicetower_tray_d", self.dicetower_tray_d)
        self.q.setValue("dicetower_rim", self.dicetower_rim)
        self.q.setValue("automaton_w", self.automaton_w)
        self.q.setValue("automaton_d", self.automaton_d)
        self.q.setValue("automaton_h", self.automaton_h)
        self.q.setValue("automaton_t", self.automaton_t)
        self.q.setValue("automaton_shaft", self.automaton_shaft)
        self.q.setValue("automaton_cams", self.automaton_cams)
        self.q.setValue("automaton_kinds", self.automaton_kinds)
        self.q.setValue("automaton_cam", self.automaton_cam)
        self.q.setValue("automaton_lift", self.automaton_lift)
        self.q.setValue("trussbridge_kind", self.trussbridge_kind)
        self.q.setValue("trussbridge_span", self.trussbridge_span)
        self.q.setValue("trussbridge_height", self.trussbridge_height)
        self.q.setValue("trussbridge_bays", self.trussbridge_bays)
        self.q.setValue("trussbridge_member", self.trussbridge_member)
        self.q.setValue("trussbridge_width", self.trussbridge_width)
        self.q.setValue("trussbridge_t", self.trussbridge_t)
        self.q.setValue("xylophone_low", self.xylophone_low)
        self.q.setValue("xylophone_count", self.xylophone_count)
        self.q.setValue("xylophone_scale", self.xylophone_scale)
        self.q.setValue("xylophone_material", self.xylophone_material)
        self.q.setValue("xylophone_speed", self.xylophone_speed)
        self.q.setValue("xylophone_t", self.xylophone_t)
        self.q.setValue("xylophone_width", self.xylophone_width)
        self.q.setValue("screw_hole_kind", self.screw_hole_kind)
        self.q.setValue("screw_hole_clearance", self.screw_hole_clearance)
        self.q.setValue("screw_hole_teardrop", self.screw_hole_teardrop)
        self.q.setValue("clearance_test_pin", self.clearance_test_pin)
        self.q.setValue("clearance_test_first", self.clearance_test_first)
        self.q.setValue("clearance_test_step", self.clearance_test_step)
        self.q.setValue("kumiko_kind", self.kumiko_kind)
        self.q.setValue("kumiko_w", self.kumiko_w)
        self.q.setValue("kumiko_h", self.kumiko_h)
        self.q.setValue("kumiko_cell", self.kumiko_cell)
        self.q.setValue("kumiko_lath", self.kumiko_lath)
        self.q.setValue("kumiko_frame", self.kumiko_frame)
        self.q.setValue("kumiko_engrave", self.kumiko_engrave)
        self.q.setValue("celtic_shape", self.celtic_shape)
        self.q.setValue("celtic_kind", self.celtic_kind)
        self.q.setValue("celtic_w", self.celtic_w)
        self.q.setValue("celtic_h", self.celtic_h)
        self.q.setValue("marblerun_w", self.marblerun_w)
        self.q.setValue("marblerun_ramps", self.marblerun_ramps)
        self.q.setValue("marblerun_marble", self.marblerun_marble)
        self.q.setValue("marblerun_slope", self.marblerun_slope)
        self.q.setValue("marblerun_spacing", self.marblerun_spacing)
        self.q.setValue("marblerun_t", self.marblerun_t)
        self.q.setValue("marblerun_fit", self.marblerun_fit)
        self.q.setValue("celtic_cols", self.celtic_cols)
        self.q.setValue("celtic_rows", self.celtic_rows)
        self.q.setValue("celtic_band", self.celtic_band)
        self.q.setValue("celtic_crossings", self.celtic_crossings)
        self.q.setValue("celtic_frame", self.celtic_frame)
        self.q.setValue("celtic_cut", self.celtic_cut)
        self.q.setValue("celtic_slots", self.celtic_slots)
        self.q.setValue("maze_kind", self.maze_kind)
        self.q.setValue("maze_w", self.maze_w)
        self.q.setValue("maze_h", self.maze_h)
        self.q.setValue("maze_d", self.maze_d)
        self.q.setValue("maze_cols", self.maze_cols)
        self.q.setValue("maze_rows", self.maze_rows)
        self.q.setValue("maze_rings", self.maze_rings)
        self.q.setValue("maze_sectors", self.maze_sectors)
        self.q.setValue("maze_wall", self.maze_wall)
        self.q.setValue("maze_frame", self.maze_frame)
        self.q.setValue("maze_seed", self.maze_seed)
        self.q.setValue("maze_braid", self.maze_braid)
        self.q.setValue("maze_engrave", self.maze_engrave)
        self.q.setValue("maze_solution", self.maze_solution)
        self.q.setValue("birdhouse_bird", self.birdhouse_bird)
        self.q.setValue("birdhouse_t", self.birdhouse_t)
        self.q.setValue("birdhouse_hole", self.birdhouse_hole)
        self.q.setValue("birdhouse_floor_w", self.birdhouse_floor_w)
        self.q.setValue("birdhouse_floor_d", self.birdhouse_floor_d)
        self.q.setValue("birdhouse_overhang", self.birdhouse_overhang)
        self.q.setValue("birdhouse_slope", self.birdhouse_slope)
        self.q.setValue("birdhouse_drain", self.birdhouse_drain)
        self.q.setValue("birdhouse_marks", self.birdhouse_marks)
        self.q.setValue("insecthotel_w", self.insecthotel_w)
        self.q.setValue("insecthotel_h", self.insecthotel_h)
        self.q.setValue("insecthotel_d", self.insecthotel_d)
        self.q.setValue("insecthotel_t", self.insecthotel_t)
        self.q.setValue("insecthotel_pitch", self.insecthotel_pitch)
        self.q.setValue("insecthotel_overhang", self.insecthotel_overhang)
        self.q.setValue("insecthotel_rows", self.insecthotel_rows)
        self.q.setValue("insecthotel_cols", self.insecthotel_cols)
        self.q.setValue("insecthotel_bar_gap", self.insecthotel_bar_gap)
        self.q.setValue("insecthotel_bee_cells", self.insecthotel_bee_cells)
        self.q.setValue("insecthotel_marks", self.insecthotel_marks)
        self.q.setValue("batbox_w", self.batbox_w)
        self.q.setValue("batbox_h", self.batbox_h)
        self.q.setValue("batbox_gap", self.batbox_gap)
        self.q.setValue("batbox_t", self.batbox_t)
        self.q.setValue("batbox_landing", self.batbox_landing)
        self.q.setValue("batbox_vent", self.batbox_vent)
        self.q.setValue("batbox_pitch", self.batbox_pitch)
        self.q.setValue("batbox_marks", self.batbox_marks)
        self.q.setValue("lantern_sides", self.lantern_sides)
        self.q.setValue("lantern_w", self.lantern_w)
        self.q.setValue("lantern_h", self.lantern_h)
        self.q.setValue("lantern_t", self.lantern_t)
        self.q.setValue("lantern_pattern", self.lantern_pattern)
        self.q.setValue("lantern_size", self.lantern_size)
        self.q.setValue("lantern_web", self.lantern_web)
        self.q.setValue("lantern_margin", self.lantern_margin)
        self.q.setValue("lantern_seed", self.lantern_seed)
        self.q.setValue("lantern_word", self.lantern_word)
        self.q.setValue("napkin_pattern", self.napkin_pattern)
        self.q.setValue("napkin_size", self.napkin_size)
        self.q.setValue("napkin_stack", self.napkin_stack)
        self.q.setValue("napkin_t", self.napkin_t)
        self.q.setValue("napkin_wall", self.napkin_wall)
        self.q.setValue("napkin_hole", self.napkin_hole)
        self.q.setValue("napkin_web", self.napkin_web)
        self.q.setValue("napkin_seed", self.napkin_seed)
        self.q.setValue("napkin_word", self.napkin_word)
        self.q.setValue("napkin_fit", self.napkin_fit)
        self.q.setValue("tissuebox_w", self.tissuebox_w)
        self.q.setValue("tissuebox_d", self.tissuebox_d)
        self.q.setValue("tissuebox_h", self.tissuebox_h)
        self.q.setValue("tissuebox_play", self.tissuebox_play)
        self.q.setValue("tissuebox_t", self.tissuebox_t)
        self.q.setValue("tissuebox_slot_w", self.tissuebox_slot_w)
        self.q.setValue("tissuebox_slot_l", self.tissuebox_slot_l)
        self.q.setValue("tissuebox_round", self.tissuebox_round)
        self.q.setValue("tissuebox_pattern", self.tissuebox_pattern)
        self.q.setValue("tissuebox_size", self.tissuebox_size)
        self.q.setValue("tissuebox_web", self.tissuebox_web)
        self.q.setValue("tissuebox_word", self.tissuebox_word)
        self.q.setValue("tissuebox_notch", self.tissuebox_notch)
        self.q.setValue("pinhole_paper", self.pinhole_paper)
        self.q.setValue("pinhole_w", self.pinhole_w)
        self.q.setValue("pinhole_h", self.pinhole_h)
        self.q.setValue("pinhole_focal", self.pinhole_focal)
        self.q.setValue("pinhole_t", self.pinhole_t)
        self.q.setValue("pinhole_fit", self.pinhole_fit)
        self.q.setValue("pinhole_tripod", self.pinhole_tripod)
        self.q.setValue("periscope_mirror_w", self.periscope_mirror_w)
        self.q.setValue("periscope_mirror_h", self.periscope_mirror_h)
        self.q.setValue("periscope_mirror_t", self.periscope_mirror_t)
        self.q.setValue("periscope_length", self.periscope_length)
        self.q.setValue("periscope_t", self.periscope_t)
        self.q.setValue("periscope_fit", self.periscope_fit)
        self.q.setValue("periscope_mirrors", self.periscope_mirrors)
        self.q.setValue("lantern_tealight", self.lantern_tealight)
        self.q.setValue("lantern_top_hole", self.lantern_top_hole)
        self.q.setValue("spiro_kind", self.spiro_kind)
        self.q.setValue("spiro_fixed", self.spiro_fixed)
        self.q.setValue("spiro_rolling", self.spiro_rolling)
        self.q.setValue("spiro_pen", self.spiro_pen)
        self.q.setValue("spiro_copies", self.spiro_copies)
        self.q.setValue("spiro_waves", self.spiro_waves)
        self.q.setValue("spiro_amplitude", self.spiro_amplitude)
        self.q.setValue("spiro_rings", self.spiro_rings)
        self.q.setValue("spiro_spacing", self.spiro_spacing)
        self.q.setValue("spiro_phase", self.spiro_phase)
        self.q.setValue("spiro_diameter", self.spiro_diameter)
        self.q.setValue("clearance_test_count", self.clearance_test_count)
        self.q.setValue("overhang_test_first", self.overhang_test_first)
        self.q.setValue("overhang_test_step", self.overhang_test_step)
        self.q.setValue("overhang_test_count", self.overhang_test_count)
        self.q.setValue("calibration_cube_size", self.calibration_cube_size)
        self.q.setValue("calibration_cube_letters", self.calibration_cube_letters)
        self.q.setValue("calibration_cube_depth", self.calibration_cube_depth)
        self.q.setValue("bridge_test_first", self.bridge_test_first)
        self.q.setValue("bridge_test_step", self.bridge_test_step)
        self.q.setValue("bridge_test_count", self.bridge_test_count)
        self.q.setValue("bridge_test_height", self.bridge_test_height)
        self.q.setValue("bridge_test_width", self.bridge_test_width)
        self.q.setValue("stringing_test_towers", self.stringing_test_towers)
        self.q.setValue("stringing_test_distance", self.stringing_test_distance)
        self.q.setValue("stringing_test_height", self.stringing_test_height)
        self.q.setValue("stringing_test_diameter", self.stringing_test_diameter)
        self.q.setValue("stringing_test_cone", self.stringing_test_cone)
        self.q.setValue("temperature_tower_preset", self.temperature_tower_preset)
        self.q.setValue("temperature_tower_start", self.temperature_tower_start)
        self.q.setValue("temperature_tower_end", self.temperature_tower_end)
        self.q.setValue("temperature_tower_step", self.temperature_tower_step)
        self.q.setValue("pressure_advance_firmware", self.pressure_advance_firmware)
        self.q.setValue("pressure_advance_preset", self.pressure_advance_preset)
        self.q.setValue("pressure_advance_start", self.pressure_advance_start)
        self.q.setValue("pressure_advance_end", self.pressure_advance_end)
        self.q.setValue("pressure_advance_step", self.pressure_advance_step)
        self.q.setValue("first_layer_test_size", self.first_layer_test_size)
        self.q.setValue("first_layer_test_height", self.first_layer_test_height)
        self.q.setValue("first_layer_test_margin", self.first_layer_test_margin)
        self.q.setValue("flow_rate_test_start", self.flow_rate_test_start)
        self.q.setValue("flow_rate_test_end", self.flow_rate_test_end)
        self.q.setValue("flow_rate_test_step", self.flow_rate_test_step)
        self.q.setValue("max_speed_test_preset", self.max_speed_test_preset)
        self.q.setValue("max_speed_test_start", self.max_speed_test_start)
        self.q.setValue("max_speed_test_end", self.max_speed_test_end)
        self.q.setValue("max_speed_test_step", self.max_speed_test_step)
        self.q.setValue("retraction_test_preset", self.retraction_test_preset)
        self.q.setValue("retraction_test_start", self.retraction_test_start)
        self.q.setValue("retraction_test_end", self.retraction_test_end)
        self.q.setValue("retraction_test_step", self.retraction_test_step)
        self.q.setValue("hinge_slit", self.hinge_slit)
        self.q.setValue("hinge_gap", self.hinge_gap)
        self.q.setValue("hinge_pitch", self.hinge_pitch)
        self.q.setValue("hinge_margin", self.hinge_margin)
        self.q.setValue("hinge_vertical", self.hinge_vertical)
        self.q.setValue("cabinet_width", self.cabinet_width)
        self.q.setValue("cabinet_height", self.cabinet_height)
        self.q.setValue("cabinet_depth", self.cabinet_depth)
        self.q.setValue("cabinet_t", self.cabinet_t)
        self.q.setValue("cabinet_back", self.cabinet_back)
        self.q.setValue("cabinet_back_t", self.cabinet_back_t)
        self.q.setValue("cabinet_shelves", self.cabinet_shelves)
        self.q.setValue("cabinet_shelf_pins", self.cabinet_shelf_pins)
        self.q.setValue("cabinet_plinth", self.cabinet_plinth)
        self.q.setValue("cabinet_joint", self.cabinet_joint)
        self.q.setValue("cabinet_tool_d", self.cabinet_tool_d)
        self.q.setValue("cabinet_front", self.cabinet_front)
        self.q.setValue("cabinet_doors", self.cabinet_doors)
        self.q.setValue("cabinet_drawers", self.cabinet_drawers)
        self.q.setValue("cabinet_front_t", self.cabinet_front_t)
        self.q.setValue("cabinet_drawer_t", self.cabinet_drawer_t)
        self.q.setValue("vent_shape", self.vent_shape)
        self.q.setValue("vent_size", self.vent_size)
        self.q.setValue("vent_web", self.vent_web)
        self.q.setValue("vent_margin", self.vent_margin)
        self.q.setValue("vent_seed", self.vent_seed)
        self.q.setValue("vent_slot_length", self.vent_slot_length)
        self.q.setValue("vent_angle", self.vent_angle)
        self.q.setValue("fit_test_first", self.fit_test_first)
        self.q.setValue("fit_test_step", self.fit_test_step)
        self.q.setValue("fit_test_count", self.fit_test_count)
        self.q.setValue("jigsaw_over", self.jigsaw_over)
        self.q.setValue("jigsaw_width", self.jigsaw_width)
        self.q.setValue("jigsaw_height", self.jigsaw_height)
        self.q.setValue("ornament_kind", self.ornament_kind)
        self.q.setValue("ornament_size", self.ornament_size)
        self.q.setValue("ornament_names", self.ornament_names)
        self.q.setValue("ornament_hole", self.ornament_hole)
        self.q.setValue("ornament_style", self.ornament_style)
        self.q.setValue("ornament_family", self.ornament_family)
        self.q.setValue("ornament_bold", self.ornament_bold)
        self.q.setValue("mobile_levels", self.mobile_levels)
        self.q.setValue("mobile_layout", self.mobile_layout)
        self.q.setValue("mobile_kinds", ",".join(self.mobile_kinds))
        self.q.setValue("mobile_size", self.mobile_size)
        self.q.setValue("mobile_vary", self.mobile_vary)
        self.q.setValue("mobile_seed", self.mobile_seed)
        self.q.setValue("mobile_span", self.mobile_span)
        self.q.setValue("mobile_arm_w", self.mobile_arm_w)
        self.q.setValue("mobile_hole", self.mobile_hole)
        self.q.setValue("jigsaw_rows", self.jigsaw_rows)
        self.q.setValue("jigsaw_cols", self.jigsaw_cols)
        self.q.setValue("jigsaw_knob", self.jigsaw_knob)
        self.q.setValue("jigsaw_jitter", self.jigsaw_jitter)
        self.q.setValue("jigsaw_seed", self.jigsaw_seed)
        self.q.setValue("puzzle_kind", self.puzzle_kind)
        self.q.setValue("puzzle_size", self.puzzle_size)
        self.q.setValue("puzzle_unit", self.puzzle_unit)
        self.q.setValue("puzzle_tray", self.puzzle_tray)
        self.q.setValue("puzzle_name", self.puzzle_name)
        self.q.setValue("puzzle_height", self.puzzle_height)
        self.q.setValue("puzzle_family", self.puzzle_family)
        self.q.setValue("puzzle_fit", self.puzzle_fit)
        self.q.setValue("puzzle_tray_on", self.puzzle_tray_on)
        self.q.setValue("foldbox_kind", self.foldbox_kind)
        self.q.setValue("foldbox_length", self.foldbox_length)
        self.q.setValue("foldbox_width", self.foldbox_width)
        self.q.setValue("foldbox_height", self.foldbox_height)
        self.q.setValue("foldbox_thick", self.foldbox_thick)
        self.q.setValue("foldbox_glue", self.foldbox_glue)
        self.q.setValue("bookend_kind", self.bookend_kind)
        self.q.setValue("bookend_text", self.bookend_text)
        self.q.setValue("bookend_family", self.bookend_family)
        self.q.setValue("bookend_w", self.bookend_w)
        self.q.setValue("bookend_h", self.bookend_h)
        self.q.setValue("bookend_t", self.bookend_t)
        self.q.setValue("bookend_foot", self.bookend_foot)
        self.q.setValue("bookend_brace", self.bookend_brace)
        self.q.setValue("bookend_fit", self.bookend_fit)
        self.q.setValue("abacus_kind", self.abacus_kind)
        self.q.setValue("abacus_rods", self.abacus_rods)
        self.q.setValue("abacus_base", self.abacus_base)
        self.q.setValue("abacus_beads", self.abacus_beads)
        self.q.setValue("abacus_t", self.abacus_t)
        self.q.setValue("abacus_rod", self.abacus_rod)
        self.q.setValue("abacus_bead", self.abacus_bead)
        self.q.setValue("abacus_layers", self.abacus_layers)
        self.q.setValue("keyrack_shape", self.keyrack_shape)
        self.q.setValue("keyrack_text", self.keyrack_text)
        self.q.setValue("keyrack_family", self.keyrack_family)
        self.q.setValue("keyrack_w", self.keyrack_w)
        self.q.setValue("keyrack_h", self.keyrack_h)
        self.q.setValue("keyrack_t", self.keyrack_t)
        self.q.setValue("keyrack_hooks", self.keyrack_hooks)
        self.q.setValue("keyrack_hook_len", self.keyrack_hook_len)
        self.q.setValue("keyrack_shelf", self.keyrack_shelf)
        self.q.setValue("keyrack_shelf_d", self.keyrack_shelf_d)
        self.q.setValue("keyrack_fit", self.keyrack_fit)
        self.q.setValue("nametrain_name", self.nametrain_name)
        self.q.setValue("nametrain_family", self.nametrain_family)
        self.q.setValue("nametrain_bold", self.nametrain_bold)
        self.q.setValue("nametrain_h", self.nametrain_h)
        self.q.setValue("nametrain_t", self.nametrain_t)
        self.q.setValue("nametrain_wheel", self.nametrain_wheel)
        self.q.setValue("nametrain_axle", self.nametrain_axle)
        self.q.setValue("nametrain_fit", self.nametrain_fit)
        self.q.setValue("toycar_kind", self.toycar_kind)
        self.q.setValue("toycar_length", self.toycar_length)
        self.q.setValue("toycar_height", self.toycar_height)
        self.q.setValue("toycar_layers", self.toycar_layers)
        self.q.setValue("toycar_t", self.toycar_t)
        self.q.setValue("toycar_wheel", self.toycar_wheel)
        self.q.setValue("toycar_axle", self.toycar_axle)
        self.q.setValue("toycar_hubs", self.toycar_hubs)
        self.q.setValue("foldbox_dust", self.foldbox_dust)
        self.q.setValue("foldbox_card_w", self.foldbox_card_w)
        self.q.setValue("foldbox_card_h", self.foldbox_card_h)
        self.q.setValue("foldbox_folds", self.foldbox_folds)
        self.q.setValue("foldbox_orientation", self.foldbox_orientation)
        self.q.setValue("foldbox_lines", self.foldbox_lines)
        self.q.setValue("foldbox_dash", self.foldbox_dash)
        self.q.setValue("foldbox_gap", self.foldbox_gap)
        self.q.setValue("polybox_sides", self.polybox_sides)
        self.q.setValue("polybox_diameter", self.polybox_diameter)
        self.q.setValue("polybox_height", self.polybox_height)
        self.q.setValue("polybox_thick", self.polybox_thick)
        self.q.setValue("polybox_lid", self.polybox_lid)
        self.q.setValue("topo_file", self.topo_file)
        self.q.setValue("topo_layers", self.topo_layers)
        self.q.setValue("topo_width", self.topo_width)
        self.q.setValue("topo_smooth", self.topo_smooth)
        self.q.setValue("topo_min_area", self.topo_min_area)
        self.q.setValue("topo_hole", self.topo_hole)
        self.q.setValue("topo_numbers", self.topo_numbers)
        self.q.setValue("slicestack_selected", self.slicestack_selected)
        self.q.setValue("slicestack_sheet", self.slicestack_sheet)
        self.q.setValue("slicestack_scale", self.slicestack_scale)
        self.q.setValue("slicestack_row", self.slicestack_row)
        self.q.setValue("slicestack_numbers", self.slicestack_numbers)
        self.q.setValue("slicestack_hole", self.slicestack_hole)
        self.q.setValue("ringbowl_shape", self.ringbowl_shape)
        self.q.setValue("ringbowl_diameter", self.ringbowl_diameter)
        self.q.setValue("ringbowl_height", self.ringbowl_height)
        self.q.setValue("ringbowl_t", self.ringbowl_t)
        self.q.setValue("ringbowl_wall", self.ringbowl_wall)
        self.q.setValue("ringbowl_sand", self.ringbowl_sand)
        self.q.setValue("ringbowl_base", self.ringbowl_base)
        self.q.setValue("ringbowl_faceted", self.ringbowl_faceted)
        self.q.setValue("ringbowl_sides", self.ringbowl_sides)
        self.q.setValue("ringbowl_nest", self.ringbowl_nest)
        self.q.setValue("ringbowl_gap", self.ringbowl_gap)
        self.q.setValue("ringbowl_label", self.ringbowl_label)
        self.q.setValue("ringbowl_family", self.ringbowl_family)
        self.q.setValue("clock_face_shape", self.clock_face_shape)
        self.q.setValue("clock_face_size", self.clock_face_size)
        self.q.setValue("clock_face_radius", self.clock_face_radius)
        self.q.setValue("clock_face_marks", self.clock_face_marks)
        self.q.setValue("clock_face_minutes", self.clock_face_minutes)
        self.q.setValue("clock_face_numerals", self.clock_face_numerals)
        self.q.setValue("clock_face_only_quarters", self.clock_face_only_quarters)
        self.q.setValue("clock_face_height", self.clock_face_height)
        self.q.setValue("clock_face_family", self.clock_face_family)
        self.q.setValue("clock_face_bold", self.clock_face_bold)
        self.q.setValue("clock_face_hole", self.clock_face_hole)
        self.q.setValue("clock_face_keyhole", self.clock_face_keyhole)
        self.q.setValue("pcal_w", self.pcal_w)
        self.q.setValue("pcal_h", self.pcal_h)
        self.q.setValue("pcal_t", self.pcal_t)
        self.q.setValue("pcal_pin", self.pcal_pin)
        self.q.setValue("pcal_grip", self.pcal_grip)
        self.q.setValue("pcal_short", self.pcal_short)
        self.q.setValue("pcal_ridges", self.pcal_ridges)
        self.q.setValue("pcal_family", self.pcal_family)
        self.q.setValue("pcal_bold", self.pcal_bold)
        self.q.setValue("advent_shape", self.advent_shape)
        self.q.setValue("advent_w", self.advent_w)
        self.q.setValue("advent_h", self.advent_h)
        self.q.setValue("advent_border", self.advent_border)
        self.q.setValue("advent_gap", self.advent_gap)
        self.q.setValue("advent_t", self.advent_t)
        self.q.setValue("advent_spacers", self.advent_spacers)
        self.q.setValue("advent_shuffle", self.advent_shuffle)
        self.q.setValue("advent_seed", self.advent_seed)
        self.q.setValue("advent_family", self.advent_family)
        self.q.setValue("advent_bold", self.advent_bold)
        self.q.setValue("board_kind", self.board_kind)
        self.q.setValue("board_square", self.board_square)
        self.q.setValue("board_width", self.board_width)
        self.q.setValue("board_height", self.board_height)
        self.q.setValue("board_bar", self.board_bar)
        self.q.setValue("board_border", self.board_border)
        self.q.setValue("board_radius", self.board_radius)
        self.q.setValue("board_coords", self.board_coords)
        self.q.setValue("board_pieces", self.board_pieces)
        self.q.setValue("board_diameter", self.board_diameter)
        self.q.setValue("chesspieces_square", self.chesspieces_square)
        self.q.setValue("chesspieces_t", self.chesspieces_t)
        self.q.setValue("chesspieces_fit", self.chesspieces_fit)
        self.q.setValue("chesspieces_colours", self.chesspieces_colours)
        self.q.setValue("chesspieces_marks", self.chesspieces_marks)
        self.q.setValue("chesspieces_kinds", ",".join(self.chesspieces_kinds))
        self.q.setValue("material_test_kind", self.material_test_kind)
        self.q.setValue("material_test_power_from", self.material_test_power_from)
        self.q.setValue("material_test_power_to", self.material_test_power_to)
        self.q.setValue("material_test_speed_from", self.material_test_speed_from)
        self.q.setValue("material_test_speed_to", self.material_test_speed_to)
        self.q.setValue("material_test_cols", self.material_test_cols)
        self.q.setValue("material_test_rows", self.material_test_rows)
        self.q.setValue("material_test_cell", self.material_test_cell)
        self.q.setValue("material_test_gap", self.material_test_gap)
        self.q.setValue("material_test_passes", self.material_test_passes)
        self.q.setValue("name_list_names", self.name_list_names)
        self.q.setValue("name_list_kind", self.name_list_kind)
        self.q.setValue("name_list_w", self.name_list_w)
        self.q.setValue("name_list_h", self.name_list_h)
        self.q.setValue("name_list_radius", self.name_list_radius)
        self.q.setValue("name_list_margin", self.name_list_margin)
        self.q.setValue("name_list_hole", self.name_list_hole)
        self.q.setValue("name_list_family", self.name_list_family)
        self.q.setValue("name_list_bold", self.name_list_bold)
        self.q.setValue("lsign_text", self.lsign_text)
        self.q.setValue("lsign_family", self.lsign_family)
        self.q.setValue("lsign_bold", self.lsign_bold)
        self.q.setValue("lsign_h", self.lsign_h)
        self.q.setValue("lsign_count", self.lsign_count)
        self.q.setValue("lsign_step", self.lsign_step)
        self.q.setValue("lsign_backing", self.lsign_backing)
        self.q.setValue("lsign_margin", self.lsign_margin)
        self.q.setValue("lsign_radius", self.lsign_radius)
        self.q.setValue("lsign_pins", self.lsign_pins)
        self.q.setValue("lsign_pin_d", self.lsign_pin_d)
        self.q.setValue("pframe_photo", self.pframe_photo)
        self.q.setValue("pframe_w", self.pframe_w)
        self.q.setValue("pframe_h", self.pframe_h)
        self.q.setValue("pframe_landscape", self.pframe_landscape)
        self.q.setValue("pframe_border", self.pframe_border)
        self.q.setValue("pframe_window", self.pframe_window)
        self.q.setValue("pframe_radius", self.pframe_radius)
        self.q.setValue("pframe_mat", self.pframe_mat)
        self.q.setValue("pframe_t", self.pframe_t)
        self.q.setValue("pframe_spacers", self.pframe_spacers)
        self.q.setValue("pframe_hanger", self.pframe_hanger)
        self.q.setValue("pframe_stand", self.pframe_stand)
        self.q.setValue("pframe_pins", self.pframe_pins)
        self.q.setValue("shadowbox_w", self.shadowbox_w)
        self.q.setValue("shadowbox_h", self.shadowbox_h)
        self.q.setValue("shadowbox_layers", self.shadowbox_layers)
        self.q.setValue("shadowbox_scene", self.shadowbox_scene)
        self.q.setValue("shadowbox_seed", self.shadowbox_seed)
        self.q.setValue("shadowbox_t", self.shadowbox_t)
        self.q.setValue("shadowbox_border", self.shadowbox_border)
        self.q.setValue("shadowbox_spacers", self.shadowbox_spacers)
        self.q.setValue("shadowbox_led", self.shadowbox_led)
        self.q.setValue("shadowbox_pins", self.shadowbox_pins)
        self.q.setValue("gear_teeth", self.gear_teeth)
        self.q.setValue("gear_module", self.gear_module)
        self.q.setValue("gear_angle", self.gear_angle)
        self.q.setValue("gear_bore", self.gear_bore)
        self.q.setValue("gear_backlash", self.gear_backlash)
        self.q.setValue("gear_thickness", self.gear_thickness)
        self.q.setValue("box3d_length", self.box3d_length)
        self.q.setValue("box3d_width", self.box3d_width)
        self.q.setValue("box3d_height", self.box3d_height)
        self.q.setValue("box3d_wall", self.box3d_wall)
        self.q.setValue("box3d_floor", self.box3d_floor)
        self.q.setValue("box3d_radius", self.box3d_radius)
        self.q.setValue("box3d_lid", self.box3d_lid)
        self.q.setValue("box3d_lip", self.box3d_lip)
        self.q.setValue("box3d_clearance", self.box3d_clearance)
        self.q.setValue("box3d_screws", self.box3d_screws)
        self.q.setValue("box3d_vents", self.box3d_vents)
        self.q.setValue("box3d_board", self.box3d_board)
        self.q.setValue("box3d_board_height", self.box3d_board_height)
        self.q.setValue("project_box_kicad", self.project_box_kicad)
        self.q.setValue("knob_diameter", self.knob_diameter)
        self.q.setValue("knob_height", self.knob_height)
        self.q.setValue("knob_grip", self.knob_grip)
        self.q.setValue("knob_lobes", self.knob_lobes)
        self.q.setValue("knob_kind", self.knob_kind)
        self.q.setValue("knob_bore", self.knob_bore)
        self.q.setValue("knob_clearance", self.knob_clearance)
        self.q.setValue("knob_shaft_d", self.knob_shaft_d)
        self.q.setValue("knob_flat", self.knob_flat)
        self.q.setValue("standoff_height", self.standoff_height)
        self.q.setValue("standoff_outer", self.standoff_outer)
        self.q.setValue("standoff_shape", self.standoff_shape)
        self.q.setValue("standoff_kind", self.standoff_kind)
        self.q.setValue("standoff_bore", self.standoff_bore)
        self.q.setValue("standoff_clearance", self.standoff_clearance)
        self.q.setValue("standoff_count", self.standoff_count)
        self.q.setValue("label_text", self.label_text)
        self.q.setValue("label_height", self.label_height)
        self.q.setValue("label_thickness", self.label_thickness)
        self.q.setValue("label_relief", self.label_relief)
        self.q.setValue("label_mode", self.label_mode)
        self.q.setValue("label_margin", self.label_margin)
        self.q.setValue("label_radius", self.label_radius)
        self.q.setValue("label_hole", self.label_hole)
        self.q.setValue("braille_text", self.braille_text)
        self.q.setValue("braille_margin", self.braille_margin)
        self.q.setValue("braille_thickness", self.braille_thickness)
        self.q.setValue("braille_radius", self.braille_radius)
        self.q.setValue("braille_hole", self.braille_hole)
        self.q.setValue("braille_letters", self.braille_letters)
        self.q.setValue("qr_text", self.qr_text)
        self.q.setValue("qr_ecc", self.qr_ecc)
        self.q.setValue("qr_module", self.qr_module)
        self.q.setValue("qr_thickness", self.qr_thickness)
        self.q.setValue("qr_relief", self.qr_relief)
        self.q.setValue("qr_mode", self.qr_mode)
        self.q.setValue("qr_quiet", self.qr_quiet)
        self.q.setValue("qr_radius", self.qr_radius)
        self.q.setValue("qr_hole", self.qr_hole)
        self.q.setValue("qr_caption", self.qr_caption)
        self.q.setValue("qr_plate_color", self.qr_plate_color)
        self.q.setValue("qr_code_color", self.qr_code_color)
        self.q.setValue("text3d_text", self.text3d_text)
        self.q.setValue("text3d_family", self.text3d_family)
        self.q.setValue("text3d_height", self.text3d_height)
        self.q.setValue("text3d_depth", self.text3d_depth)
        self.q.setValue("text3d_bold", self.text3d_bold)
        self.q.setValue("text3d_align", self.text3d_align)
        self.q.setValue("text3d_path", self.text3d_path)
        self.q.setValue("text3d_radius", self.text3d_radius)
        self.q.setValue("text3d_inside", self.text3d_inside)
        self.q.setValue("face_text_source", self.face_text_source)
        self.q.setValue("face_text_mode", self.face_text_mode)
        self.q.setValue("face_text_file", self.face_text_file)
        self.q.setValue("face_text_width", self.face_text_width)
        self.q.setValue("face_text_ecc", self.face_text_ecc)
        self.q.setValue("face_text_relief", self.face_text_relief)
        self.q.setValue("face_text_rotation", self.face_text_rotation)
        self.q.setValue("face_text_offset_x", self.face_text_offset_x)
        self.q.setValue("face_text_offset_y", self.face_text_offset_y)
        self.q.setValue("face_text_color", self.face_text_color)
        self.q.setValue("face_texture_pattern", self.face_texture_pattern)
        self.q.setValue("face_texture_mode", self.face_texture_mode)
        self.q.setValue("face_texture_pitch", self.face_texture_pitch)
        self.q.setValue("face_texture_depth", self.face_texture_depth)
        self.q.setValue("face_texture_angle", self.face_texture_angle)
        self.q.setValue("face_texture_margin", self.face_texture_margin)
        self.q.setValue("wrap_text_source", self.wrap_text_source)
        self.q.setValue("wrap_text_mode", self.wrap_text_mode)
        self.q.setValue("wrap_text_depth", self.wrap_text_depth)
        self.q.setValue("wrap_text_angle", self.wrap_text_angle)
        self.q.setValue("wrap_text_offset", self.wrap_text_offset)
        self.q.setValue("wrap_text_color", self.wrap_text_color)
        self.q.setValue("clip_cable_d", self.clip_cable_d)
        self.q.setValue("clip_width", self.clip_width)
        self.q.setValue("clip_wall", self.clip_wall)
        self.q.setValue("clip_opening", self.clip_opening)
        self.q.setValue("clip_base", self.clip_base)
        self.q.setValue("clip_bore", self.clip_bore)
        self.q.setValue("clip_count", self.clip_count)
        self.q.setValue("hinge_length", self.hinge_length)
        self.q.setValue("hinge_width", self.hinge_width)
        self.q.setValue("hinge_thickness", self.hinge_thickness)
        self.q.setValue("hinge_knuckles", self.hinge_knuckles)
        self.q.setValue("hinge_clearance", self.hinge_clearance)
        self.q.setValue("hinge_pin_d", self.hinge_pin_d)
        self.q.setValue("hinge_face_offset", self.hinge_face_offset)
        self.q.setValue("box_pin_d", self.box_pin_d)
        self.q.setValue("hinge_face_count", self.hinge_face_count)
        self.q.setValue("ball_joint_ball", self.ball_joint_ball)
        self.q.setValue("ball_joint_clearance", self.ball_joint_clearance)
        self.q.setValue("ball_joint_stem", self.ball_joint_stem)
        self.q.setValue("ball_joint_swing", self.ball_joint_swing)
        self.q.setValue("ball_joint_wall", self.ball_joint_wall)
        self.q.setValue("ball_joint_base", self.ball_joint_base)
        self.q.setValue("ball_joint_stem_len", self.ball_joint_stem_len)
        self.q.setValue("ball_joint_grip", self.ball_joint_grip)
        for key in ("snap_material", "snap_length", "snap_thickness", "snap_width",
                    "snap_undercut", "snap_releasable"):
            self.q.setValue(key, getattr(self, key))
        for key in ("spring_kind", "spring_material", "spring_folds", "spring_length",
                    "spring_thickness", "spring_gap", "spring_height", "spring_hole",
                    "spring_turns", "spring_inner", "spring_bore", "spring_lug"):
            self.q.setValue(key, getattr(self, key))
        self.q.setValue("battery_cell", self.battery_cell)
        self.q.setValue("battery_count", self.battery_count)
        self.q.setValue("battery_wall", self.battery_wall)
        self.q.setValue("battery_clearance", self.battery_clearance)
        self.q.setValue("battery_grip", self.battery_grip)
        self.q.setValue("battery_screw", self.battery_screw)
        self.q.setValue("bin_length", self.bin_length)
        self.q.setValue("bin_width", self.bin_width)
        self.q.setValue("bin_height", self.bin_height)
        self.q.setValue("bin_wall", self.bin_wall)
        self.q.setValue("bin_floor", self.bin_floor)
        self.q.setValue("bin_radius", self.bin_radius)
        self.q.setValue("bin_cols", self.bin_cols)
        self.q.setValue("bin_rows", self.bin_rows)
        self.q.setValue("bin_label", self.bin_label)
        self.q.setValue("bin_hanger", self.bin_hanger)
        self.q.setValue("bin_stack", self.bin_stack)
        self.q.setValue("bin_scoop", self.bin_scoop)
        self.q.setValue("bin_label_text", self.bin_label_text)
        self.q.setValue("rack_cols", self.rack_cols)
        self.q.setValue("rack_rows", self.rack_rows)
        self.q.setValue("rack_cell_w", self.rack_cell_w)
        self.q.setValue("rack_cell_h", self.rack_cell_h)
        self.q.setValue("rack_plate", self.rack_plate)
        self.q.setValue("rack_screw", self.rack_screw)
        self.q.setValue("chain_width", self.chain_width)
        self.q.setValue("chain_height", self.chain_height)
        self.q.setValue("chain_wall", self.chain_wall)
        self.q.setValue("chain_links", self.chain_links)
        self.q.setValue("chain_bend", self.chain_bend)
        for key in ("peg_kind", "peg_width", "peg_reach", "peg_board", "peg_size", "peg_cols",
                    "peg_rows", "peg_standoff"):
            self.q.setValue(key, getattr(self, key))
        for key in ("hose_d1", "hose_d2", "hose_wall", "hose_barbs", "hose_straight"):
            self.q.setValue(key, getattr(self, key))
        for key in ("loft_bottom_kind", "loft_bottom_diameter", "loft_bottom_width",
                    "loft_bottom_height", "loft_top_kind", "loft_top_diameter",
                    "loft_top_width", "loft_top_height", "loft_height", "loft_wall",
                    "loft_offset_x", "loft_offset_y", "loft_angle", "loft_spigot_bottom",
                    "loft_spigot_top", "loft_flare"):
            self.q.setValue(key, getattr(self, key))
        for key in ("hose_clamp_diameter", "hose_clamp_thickness", "hose_clamp_width",
                    "hose_clamp_smaller", "hose_clamp_larger", "hose_clamp_squeeze",
                    "hose_clamp_pitch", "hose_clamp_material"):
            self.q.setValue(key, getattr(self, key))
        for key in ("fan_size", "fan_pattern", "fan_thickness", "fan_bar", "fan_gap"):
            self.q.setValue(key, getattr(self, key))
        for key in ("grommet_hole", "grommet_desk", "grommet_flange", "grommet_wall",
                    "grommet_slot", "grommet_lid"):
            self.q.setValue(key, getattr(self, key))
        for key in ("bracket_leg_a", "bracket_leg_b", "bracket_width", "bracket_thickness",
                    "bracket_fillet", "bracket_holes", "bracket_screw", "bracket_countersink",
                    "bracket_gussets"):
            self.q.setValue(key, getattr(self, key))
        for key in ("slice_printer", "slice_variant", "slice_material", "slice_quality",
                    "slice_adhesion", "slice_infill", "slice_support", "slice_support_style",
                    "slice_infill_pattern", "slice_paint", "slice_changes",
                    "slice_change_command",
                    "slice_adaptive", "slice_ironing", "slice_fuzzy", "slice_fuzz",
                    "slice_walls", "slice_seam", "slice_vase", "slice_vase_bottom",
                    "slice_thumbnail",
                    "slice_calibration",
                    "slice_preset"):
            self.q.setValue(key, getattr(self, key))
        self.q.setValue("slice_presets", slice_presets.to_lines(self.slice_presets))
        for key in ("resin_printer", "resin_level", "resin_layer", "resin_exposure",
                    "resin_bottom_exposure", "resin_bottom_layers", "resin_density",
                    "resin_elevation", "resin_supports", "resin_pad", "resin_hollow",
                    "resin_wall", "resin_drain"):
            self.q.setValue(key, getattr(self, key))
        for key in ("tie_mount_base", "tie_mount_tie_width", "tie_mount_tie_thick",
                    "tie_mount_height", "tie_mount_screw", "tie_mount_countersink",
                    "tie_mount_ways"):
            self.q.setValue(key, getattr(self, key))
        for key in ("bit_holder_cols", "bit_holder_rows", "bit_holder_depth", "bit_holder_fit",
                    "bit_holder_pitch", "bit_holder_angle", "bit_holder_label"):
            self.q.setValue(key, getattr(self, key))
        for key in ("card_holder_sd", "card_holder_micro", "card_holder_usb", "card_holder_rows",
                    "card_holder_depth", "card_holder_fit"):
            self.q.setValue(key, getattr(self, key))
        for key in ("wall_hook_reach", "wall_hook_rise", "wall_hook_width",
                    "wall_hook_thickness", "wall_hook_plate", "wall_hook_holes",
                    "wall_hook_screw", "wall_hook_countersink"):
            self.q.setValue(key, getattr(self, key))
        for key in ("french_cleat_kind", "french_cleat_thickness", "french_cleat_height",
                    "french_cleat_length", "french_cleat_spacing", "french_cleat_screw",
                    "french_cleat_width", "french_cleat_reach", "french_cleat_rod_d",
                    "french_cleat_bin_h"):
            self.q.setValue(key, getattr(self, key))
        for key in ("bearing_block_bearing", "bearing_block_fit", "bearing_block_kind",
                    "bearing_block_wall", "bearing_block_lip", "bearing_block_base",
                    "bearing_block_screw", "bearing_block_slots"):
            self.q.setValue(key, getattr(self, key))
        for key in ("phone_stand_width", "phone_stand_angle", "phone_stand_back",
                    "phone_stand_device", "phone_stand_lip", "phone_stand_cable"):
            self.q.setValue(key, getattr(self, key))
        for key in ("spool_adapter_hub", "spool_adapter_depth", "spool_adapter_lip",
                    "spool_adapter_rod", "spool_adapter_bearing", "spool_adapter_spokes"):
            self.q.setValue(key, getattr(self, key))
        for key in ("pulley_idler", "pulley_profile", "pulley_teeth", "pulley_width",
                    "pulley_clearance", "pulley_flanges", "pulley_flange", "pulley_hub",
                    "pulley_hub_d", "pulley_hub_h", "pulley_bore", "pulley_flat", "pulley_nut",
                    "pulley_bearing"):
            self.q.setValue(key, getattr(self, key))
        for key in ("cable_gland_cable", "cable_gland_wall", "cable_gland_size",
                    "cable_gland_seal", "cable_gland_squeeze", "cable_gland_fingers"):
            self.q.setValue(key, getattr(self, key))
        for key in ("planetary_ratio", "planetary_stages", "planetary_module",
                    "planetary_planets", "planetary_width", "planetary_input",
                    "planetary_shaft", "planetary_output"):
            self.q.setValue(key, getattr(self, key))
        for key in ("drawer_organizer_length", "drawer_organizer_width", "drawer_organizer_height",
                    "drawer_organizer_clearance", "drawer_organizer_cols", "drawer_organizer_rows",
                    "drawer_organizer_wall", "drawer_organizer_floor", "drawer_organizer_radius",
                    "drawer_organizer_finger"):
            self.q.setValue(key, getattr(self, key))
        for key in ("plant_pot_diameter", "plant_pot_height", "plant_pot_taper", "plant_pot_wall",
                    "plant_pot_holes", "plant_pot_shape", "plant_pot_saucer"):
            self.q.setValue(key, getattr(self, key))
        for key in ("lamp_shade_height", "lamp_shade_diameter", "lamp_shade_wall",
                    "lamp_shade_preset", "lamp_shade_points", "lamp_shade_pattern",
                    "lamp_shade_ribs", "lamp_shade_rib_profile", "lamp_shade_facets",
                    "lamp_shade_depth", "lamp_shade_twist", "lamp_shade_socket",
                    "lamp_shade_hole", "lamp_shade_spokes", "lamp_shade_clearance",
                    "lamp_shade_lip"):
            self.q.setValue(key, getattr(self, key))
        for key in ("cable_winder_length", "cable_winder_width", "cable_winder_thickness",
                    "cable_winder_slot", "cable_winder_depth", "cable_winder_keyhole",
                    "cable_winder_label"):
            self.q.setValue(key, getattr(self, key))
        for key in ("lithophane_image", "lithophane_width", "lithophane_thin",
                    "lithophane_thick", "lithophane_border", "lithophane_pixel",
                    "lithophane_invert"):
            self.q.setValue(key, getattr(self, key))
        for key in ("screw_jar_diameter", "screw_jar_height", "screw_jar_wall", "screw_jar_pitch",
                    "screw_jar_thread_len", "screw_jar_clearance", "screw_jar_grip"):
            self.q.setValue(key, getattr(self, key))
        for key in ("hex_key_holder_sizes", "hex_key_holder_clearance", "hex_key_holder_depth",
                    "hex_key_holder_gap", "hex_key_holder_margin", "hex_key_holder_steps",
                    "hex_key_holder_labels"):
            self.q.setValue(key, getattr(self, key))
        for key in ("bag_clip_length", "bag_clip_arm", "bag_clip_thickness", "bag_clip_gap",
                    "bag_clip_loop", "bag_clip_teeth"):
            self.q.setValue(key, getattr(self, key))
        for key in ("coaster_shape", "coaster_size", "coaster_thickness", "coaster_rim",
                    "coaster_pattern"):
            self.q.setValue(key, getattr(self, key))
        for key in ("cookie_cutter_source", "cookie_cutter_text", "cookie_cutter_family",
                    "cookie_cutter_bold", "cookie_cutter_file", "cookie_cutter_width",
                    "cookie_cutter_wall", "cookie_cutter_height", "cookie_cutter_flange",
                    "cookie_cutter_flange_thickness", "cookie_cutter_edge",
                    "cookie_cutter_stamp"):
            self.q.setValue(key, getattr(self, key))
        for key in ("tool_insert_source", "tool_insert_kind", "tool_insert_file",
                    "tool_insert_cols", "tool_insert_rows", "tool_insert_units",
                    "tool_insert_length", "tool_insert_width", "tool_insert_height",
                    "tool_insert_clearance", "tool_insert_depth", "tool_insert_scale",
                    "tool_insert_notches", "tool_insert_magnets"):
            self.q.setValue(key, getattr(self, key))
        for key in ("photo_trace_paper", "photo_trace_auto", "photo_trace_level",
                    "photo_trace_clearance", "photo_trace_simplify", "photo_trace_min_area"):
            self.q.setValue(key, getattr(self, key))
        for key in ("bed_photo_corners", "bed_photo_w", "bed_photo_h", "bed_photo_show"):
            self.q.setValue(key, getattr(self, key))
        for key in ("filament_clip_flange", "filament_clip_filament", "filament_clip_count",
                    "filament_clip_thickness"):
            self.q.setValue(key, getattr(self, key))
        for key in ("plant_label_text", "plant_label_width", "plant_label_head",
                    "plant_label_stake", "plant_label_thickness", "plant_label_raised"):
            self.q.setValue(key, getattr(self, key))
        for key in ("desk_hook_desk", "desk_hook_grip", "desk_hook_drop", "desk_hook_hook",
                    "desk_hook_wall", "desk_hook_width"):
            self.q.setValue(key, getattr(self, key))
        for key in ("door_wedge_length", "door_wedge_height", "door_wedge_tip",
                    "door_wedge_width", "door_wedge_ridges", "door_wedge_hole"):
            self.q.setValue(key, getattr(self, key))
        for key in ("soap_dish_length", "soap_dish_width", "soap_dish_rim", "soap_dish_wall",
                    "soap_dish_ribs"):
            self.q.setValue(key, getattr(self, key))
        for key in ("pen_cup_diameter", "pen_cup_height", "pen_cup_wall", "pen_cup_floor",
                    "pen_cup_columns", "pen_cup_windows"):
            self.q.setValue(key, getattr(self, key))
        for key in ("kaleidoscope_mirror_w", "kaleidoscope_length", "kaleidoscope_mirror_t",
                    "kaleidoscope_mirrors", "kaleidoscope_wall", "kaleidoscope_fit"):
            self.q.setValue(key, getattr(self, key))
        for key in ("wind_meter_cup", "wind_meter_arm", "wind_meter_cups", "wind_meter_wall",
                    "wind_meter_magnet_d", "wind_meter_magnet_h"):
            self.q.setValue(key, getattr(self, key))
        for key in ("cable_comb_cables", "cable_comb_cable", "cable_comb_thickness",
                    "cable_comb_snap"):
            self.q.setValue(key, getattr(self, key))
        for key in ("grid_kind", "grid_cols", "grid_rows", "grid_units", "grid_divisions",
                    "grid_lip", "grid_magnets", "grid_scoop", "grid_label"):
            self.q.setValue(key, getattr(self, key))
        for key in ("gridfinity_drawer_w", "gridfinity_drawer_d", "gridfinity_clearance",
                    "gridfinity_joints"):
            self.q.setValue(key, getattr(self, key))
        self.q.setValue("rack_panel_cols", self.rack_panel_cols)
        self.q.setValue("tab_count", self.tab_count)
        self.q.setValue("tab_width", self.tab_width)
        self.q.setValue("tab_outer_only", self.tab_outer_only)
        self.q.setValue("tiling_tile_w", self.tiling_tile_w)
        self.q.setValue("tiling_tile_h", self.tiling_tile_h)
        self.q.setValue("tiling_margin", self.tiling_margin)
        self.q.setValue("tiling_joint", self.tiling_joint)
        self.q.setValue("tiling_joint_size", self.tiling_joint_size)
        self.q.setValue("tiling_fit", self.tiling_fit)
        self.q.setValue("tiling_labels", self.tiling_labels)
        self.q.setValue("stencil_bridge", self.stencil_bridge)
        self.q.setValue("stencil_count", self.stencil_count)
        self.q.setValue("stencil_angle", self.stencil_angle)
        self.q.setValue("stencil_min_island", self.stencil_min_island)
        for key in ("edgelit_margin", "edgelit_shape", "edgelit_radius", "edgelit_mirror",
                    "edgelit_acrylic", "edgelit_sheet", "edgelit_led_w", "edgelit_led_h",
                    "edgelit_cable"):
            self.q.setValue(key, getattr(self, key))
        self.q.setValue("stamp_margin", self.stamp_margin)
        self.q.setValue("stamp_shape", self.stamp_shape)
        self.q.setValue("stamp_radius", self.stamp_radius)
        self.q.setValue("stamp_mirror", self.stamp_mirror)
        self.q.setValue("stamp_shoulder", self.stamp_shoulder)
        self.q.setValue("stamp_steps", self.stamp_steps)
        self.q.setValue("stamp_power", self.stamp_power)
        self.q.setValue("printcut_offset", self.printcut_offset)
        self.q.setValue("printcut_size", self.printcut_size)
        self.q.setValue("corner_radius", self.corner_radius)
        self.q.setValue("dogbone_tool_d", self.dogbone_tool_d)
        self.q.setValue("inlay_tool_d", self.inlay_tool_d)
        self.q.setValue("inlay_gap", self.inlay_gap)
        self.q.setValue("inlay_depth", self.inlay_depth)
        for key in ("flatpack_kind", "flatpack_edge", "flatpack_t", "flatpack_tab_w",
                    "flatpack_count", "flatpack_fit"):
            self.q.setValue(key, getattr(self, key))
        self.q.setValue("recent", self.recent[:8])
        self.q.setValue(part_favourites.SETTINGS_KEY,
                        part_favourites.save(self.part_favourites))
        self.q.setValue("printers", [printer_link.to_json(conn) for conn in self.printers])
        self.q.setValue("print_notifications", self.print_notifications)
        self.q.setValue("printer_cameras_on", self.printer_cameras_on)
        self.q.setValue("spools", spools.to_lines(self.spools))
        self.q.setValue("spool_for_slot", spools.slot_ids(self.spool_for_slot))
        self.q.setValue("spoolman_url", str(self.spoolman_url or ""))
        self.q.setValue("print_history", print_history.from_values(self.print_history))
        self.q.setValue("print_queue", print_queue.from_values(self.print_queue))
        self.q.setValue("calibrations", calibrations.to_lines(self.calibrations))
        self.q.sync()   # now on disk, so the next Settings (or the next start) reads these


#: one file-dialog filter per 3D format Volura imports
MESH_FILTERS = ["STL (*.stl)", "OBJ (*.obj)", "3MF (*.3mf)", "PLY (*.ply)", "OFF (*.off)",
                "AMF (*.amf)", "glTF (*.glb *.gltf)", "COLLADA (*.dae)", "STEP (*.step *.stp)",
                "SketchUp (*.skp)"]


def mesh_filter():
    """The file-dialog filter for every 3D format Volura imports."""
    return tr("3D models") + " (" + " ".join(f"*{e}" for e in MESH_EXTENSIONS) + ")"


# ---------------------------------------------------------------- dialogs

SHOW_WELCOME_KEY = "show_welcome"


def welcome_enabled():
    """Help > Welcome to Volura at startup, unless the user unchecked the box."""
    return qsettings().value(SHOW_WELCOME_KEY, True) in (True, "true", "1", 1)


UPDATE_DELAY_MS = 4000             # not right at startup: the window comes first
POOL_PREWARM_MS = 2000             # boot the worker processes shortly after the window shows
UPDATE_INTERVAL = 24 * 3600        # automatically at most once a day
UPDATE_LAST_KEY = "update/last_check"
UPDATE_SKIP_KEY = "update/skip"
#: the AI option the user asked for together with an update; the new version fetches it
AI_AFTER_UPDATE_KEY = "update/ai_after_update"
AI_DELAY_MS = 8000                 # the AI models after the update check, not with it


class _Bridge(QObject):
    """Brings the outcome of a background thread back to the main thread."""

    done = Signal(object, object)          # result, error
    progress = Signal(int, int)


def run_in_background(work, on_done, on_progress=None):
    """`work(progress)` in a thread; `on_done(result, error)` in the main thread."""
    bridge = _Bridge()
    bridge.done.connect(on_done)
    if on_progress is not None:
        bridge.progress.connect(on_progress)

    def run():
        try:
            result = work(bridge.progress.emit)
        except Exception as e:               # network errors belong in the message, not in a crash
            bridge.done.emit(None, e)
        else:
            bridge.done.emit(result, None)
    threading.Thread(target=run, daemon=True).start()
    return bridge


def is_offscreen():
    """True when Qt runs without a display, which is how the tests run."""
    if os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen":
        return True
    app = QApplication.instance()
    return app is not None and app.platformName() == "offscreen"


AUTOSAVE_NAME = "autosave.volura"
AUTOSAVE_INTERVAL_MS = 5 * 60 * 1000      # autosave, like SketchUp


def autosave_path():
    """<AppDataLocation>/autosave.volura: the model of the last session."""
    return os.path.join(errors.log_dir(), AUTOSAVE_NAME)


def remove_autosave():
    try:
        os.remove(autosave_path())
    except OSError:
        pass


class WelcomeDialog(QDialog):
    """Help > Welcome to Volura, the welcome screen of SketchUp 2017."""

    STEPS = ((tr("Draw a shape"), tr("Line (L), Rectangle (R), Circle (C) or Polygon: Volura makes "
                                     "a face of every closed shape.")),
             (tr("Push/Pull"), tr("Choose Push/Pull (P), click the face and type a distance: a "
                                  "volume appears. Going down makes a recess or hole.")),
             (tr("Export to your slicer"), tr("File > Export as 3MF (multicolor) or STL, and open "
                                              "the file in PrusaSlicer, OrcaSlicer or Bambu "
                                              "Studio.")))

    def __init__(self, win):
        super().__init__(win)
        self.setWindowTitle(tr("Welcome to Volura"))
        self.resize(700, 430)
        lay = QVBoxLayout(self)
        title = QLabel("Volura")
        title.setStyleSheet(f"font-size: 34px; font-weight: bold; color: {theme.color('title')};")
        lay.addWidget(title)
        lay.addWidget(QLabel(tr("<b>3D modeling for 3D printing, like in SketchUp 2017.</b>")))
        lay.addSpacing(10)
        muted = theme.color("muted")
        for i, (head, text) in enumerate(self.STEPS, 1):
            step = QLabel(f"<b>{i}. {head}</b><br><span style='color:{muted}'>{text}</span>")
            step.setWordWrap(True)
            step.setTextFormat(Qt.RichText)
            lay.addWidget(step)
        lay.addStretch(1)
        self.show_at_start = QCheckBox(tr("Always show at startup"))
        self.show_at_start.setChecked(welcome_enabled())
        self.show_at_start.toggled.connect(self.save)
        lay.addWidget(self.show_at_start)
        row = QHBoxLayout()
        row.addStretch(1)
        start = QPushButton(tr("Start Using Volura"))
        start.setDefault(True)
        start.clicked.connect(self.accept)
        row.addWidget(start)
        lay.addLayout(row)

    def save(self, on=None):
        q = qsettings()
        q.setValue(SHOW_WELCOME_KEY, bool(self.show_at_start.isChecked() if on is None else on))
        q.sync()

    def accept(self):
        self.save()
        super().accept()


# ---------------------------------------------------------------- window


class MainWindow(QMainWindow, SheetMixin, PrintMixin, UiMixin):
    #: the active environment: "3d" or "2d" (the 2D worksheet); not part of the file
    mode = "3d"
    #: the tab under the viewer: "design", "laser" or "cnc" (`volura/workspaces.py`)
    workspace = workspaces.DESIGN

    def __init__(self):
        super().__init__()
        self.settings = Settings()
        set_length_precision(self.settings.length_precision)
        self.doc = Document()
        self.view = Viewport(self.doc, self.settings, self)
        self.view.tools = {cls.name: cls(self.view) for cls in TOOL_CLASSES}
        self.sheet_view = SheetView(self.doc, self.settings, self)
        self.central = QStackedWidget()
        self.central.addWidget(self.view)
        self.central.addWidget(self.sheet_view)
        # the machine on its cable stands next to the view in Laser and CNC
        self.machine_stack = QStackedWidget()
        self.machine_stack.setMinimumWidth(MACHINE_PANEL_MIN)
        self.machine_stack.hide()
        self.body_split = QSplitter(Qt.Horizontal)
        self.body_split.setChildrenCollapsible(False)
        self.body_split.addWidget(self.central)
        self.body_split.addWidget(self.machine_stack)
        self.body_split.setStretchFactor(0, 1)
        self.body_split.setStretchFactor(1, 0)
        body = QWidget(self)
        self._body_layout = QVBoxLayout(body)
        self._body_layout.setContentsMargins(0, 0, 0, 0)
        self._body_layout.setSpacing(0)
        self._body_layout.addWidget(self.body_split, 1)
        self.setCentralWidget(body)
        self.setWindowIcon(icon("app"))
        self.setAcceptDrops(True)
        self.clipboard = []
        self._busy = False          # a background job is reading the model: keep it still
        self.plate_choice = plates.ALL   # the plate the view shows; ALL is every plate at once
        self._mill3d_dialog = None   # the 3D mill dialog, open beside the model
        self._cam_workspace = None   # the CAM workspace, open beside the model
        self._printer_status = None   # what the printers on the network are doing
        self._bed_mesh = None         # how flat the bed of a Klipper printer is
        self._print_queue = None      # the prints that wait for a free printer
        self._bed_photo_src = None    # the photo of the laser bed as loaded, an (h, w, 3) array
        self.tool_actions = {}
        self.sheet_tool_actions = {}
        self.resize(1400, 900)

        self._build_statusbar()
        self._build_actions()
        self._build_menus()
        self._build_toolbars()
        self._build_docks()
        self.load_shortcuts()
        self.view.middle_pans = self.settings.key_scheme == keyschemes.FUSION_SCHEME

        self.doc.changed.connect(self.on_doc_changed)
        self.doc.selection_changed.connect(self.on_selection_changed)
        self.view.status_changed.connect(self.hint.setText)
        self.view.vcb_changed.connect(self.on_vcb_changed)
        self.view.tool_changed.connect(self.on_tool_changed)
        self.view.context_menu.connect(self.show_context_menu)
        self.view.cam_history_changed.connect(self.on_cam_history)
        self.sheet_view.status_changed.connect(self.hint.setText)
        self.sheet_view.vcb_changed.connect(self.on_vcb_changed)
        self.sheet_view.tool_changed.connect(self.on_sheet_tool_changed)
        self.sheet_view.coords_changed.connect(self.coords.setText)
        self.sheet_view.sheet_settings_requested.connect(self.open_sheet_settings)
        self.sheet_view.auto_arrange_requested.connect(self.auto_arrange)
        self.sheet_view.to_model_requested.connect(self.sheet_to_model)
        self.sheet_view.go_to_part_requested.connect(self.go_to_linked_part)
        self.sheet_view.selection_changed.connect(self.info.refresh)
        self.sheet_view.selection_changed.connect(self.refresh_stencil)
        self.sheet_view.selection_changed.connect(self.refresh_flatpack)
        self.refresh_stencil()
        self.sheet_view.selection_changed.connect(self.update_inlay_action)
        self.refresh_flatpack()
        self.set_tool("select")
        self.update_title()
        QTimer.singleShot(0, self, self.initial_view)
        QTimer.singleShot(0, self, self.show_welcome_on_startup)
        QTimer.singleShot(0, self, self.offer_autosave_restore)
        QTimer.singleShot(UPDATE_DELAY_MS, self, self.check_for_updates_on_startup)
        QTimer.singleShot(AI_DELAY_MS, self, self.update_ai_on_startup)
        QTimer.singleShot(POOL_PREWARM_MS, workers.prewarm)
        self.spacemouse = spacemouse.SpaceMouse(self)
        self.spacemouse.motion.connect(self.on_spacemouse_motion)
        self.spacemouse.command.connect(self.on_spacemouse_command)
        QTimer.singleShot(0, self, self.start_spacemouse)
        QApplication.instance().styleHints().colorSchemeChanged.connect(self._system_scheme_changed)
        self.autosave_timer = QTimer(self)
        self.autosave_timer.setInterval(AUTOSAVE_INTERVAL_MS)
        self.autosave_timer.timeout.connect(self.autosave)
        self.autosave_timer.start()
        self.print_watch = print_watch.PrintWatcher(self)   # what the printers do comes to the
                                                            # desktop, also without a window

    # ------------------------------------------------------------ autosave
    def autosave(self):
        """Autosave: every 5 minutes, only when something has changed."""
        if not self.doc.dirty:
            return False
        self.stamp_plates()
        try:
            fileio.save_document(self.doc, autosave_path())
        except Exception as e:
            errors.log_exception(note=f"autosave failed: {e}")
            return False
        return True

    def offer_autosave_restore(self):
        """At startup, ask whether the autosaved model should be restored."""
        if is_offscreen() or not os.path.exists(autosave_path()):
            return False
        r = QMessageBox.question(self, tr("Autosaved Model"),
                                 tr("There is an autosaved model from a previous session.\n\n"
                                    "Do you want to restore that model?"),
                                 QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
        if r != QMessageBox.Yes:
            remove_autosave()
            return False
        return self.restore_autosave()

    def restore_autosave(self):
        """Load the autosaved model; the document keeps its own name."""
        path = self.doc.path
        try:
            self.view.tool.reset()
            fileio.load_document(self.doc, autosave_path())
        except Exception as e:
            QMessageBox.critical(self, tr("Restore Failed"), str(e))
            return False
        self.doc.path = path
        self.doc.dirty = True
        self.doc.notify()
        self.update_title()
        self.view.zoom_extents()
        self.hint.setText(tr("Autosaved model restored."))
        return True

    def initial_view(self):
        self.view.set_view("iso")
        self.view.zoom_extents()

    # ------------------------------------------------------------ building
    def _build_statusbar(self):
        # one row over the whole width of the window: the workspace tabs, the text and the
        # 3D | 2D switch on the left, the measurements at the right end under the side bar
        sb = self.statusBar()
        sb.setSizeGripEnabled(False)
        self.hint = QLabel()
        self.hint.setObjectName("hint")
        # a long text is cut off on the right instead of pushing the window wider
        self.hint.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.coords = QLabel()
        self.coords.setObjectName("sheetCoords")
        self.coords.setToolTip(tr("Position of the cursor on the 2D worksheet"))
        self.coords.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Preferred)   # no wider than its text
        self.vcb_label = QLabel(tr("Measurements"))
        self.vcb = QLineEdit()
        self.vcb.setAccessibleName(tr("Measurements"))
        self.vcb.setFixedWidth(180)
        self.vcb.returnPressed.connect(self.on_vcb_return)
        self.mode_button = ModeSwitch()
        self.mode_button.clicked.connect(lambda checked=False: self.toggle_sheet_mode())
        self._update_mode_button()
        # the cursor position of the worksheet stands in the row of the switch, left of it: as a
        # permanent widget of the status bar it lay over the switch, because that row is as wide
        # as the viewer above it and the status bar had no room left to give it
        self.workspace_bar = workspaces.WorkspaceBar(self.mode_button, hint=self.hint,
                                                     before_switch=(self.coords,))
        self.workspace_bar.changed.connect(self.set_workspace)
        sb.addWidget(self.workspace_bar)
        self.workspace_bar.follow(self.central)   # the switch ends where the viewer ends
        sb.addPermanentWidget(self.vcb_label)
        sb.addPermanentWidget(self.vcb)
        self.coords.hide()

    def _update_mode_button(self):
        """The '3D | 2D' slide switch at the bottom right: the half of the current mode is blue."""
        two = self.mode == "2d"
        self.mode_button.setText("3D | 2D")
        self.mode_button.setChecked(two)
        self.mode_button.setToolTip(
            tr("Now: 2D worksheet — click for the 3D model (Ctrl+Shift+2)") if two
            else tr("Now: 3D model — click for the 2D worksheet (Ctrl+Shift+2)"))

    # ------------------------------------------------------------ 3D or 2D
    def set_mode(self, mode) -> bool:
        """To the 3D model or the 2D worksheet; the mode is not part of the file."""
        want = "2d" if str(mode).lower().startswith("2") else "3d"
        if want not in workspaces.VIEWS[self.workspace]:
            # the model is not in Laser, the worksheet not in Print: to Design
            self._show_workspace(workspaces.DESIGN)
        changed = want != self.mode
        self.mode = want
        self.central.setCurrentWidget(self.sheet_view if want == "2d" else self.view)
        if self.a_sheet.isChecked() != (want == "2d"):
            self.a_sheet.setChecked(want == "2d")
        self._update_mode_button()
        self.coords.setVisible(want == "2d")
        self._show_mode_toolbars(changed)
        self._show_workspace_toolbars()
        self._show_mode_menus(want)
        self._enable_3d_tools(want == "3d")
        if want == "2d":
            self.sheet_view.set_tool("select")
            self.sheet_view.setFocus()
            self.sheet_view.announce()
        else:
            self.view.setFocus()
            self.view.announce()
        self._show_layers_panel(want == "2d")
        if changed:
            self.refit_vents()        # a grille fits its outline again, also without a link
            self.sync_links("to_sheet" if want == "2d" else "to_model")
        return changed

    #: The panels of the Default Tray per tab under the viewer and per view (English keys,
    #: see PANELS): the tray only shows what belongs to the tab that is open. The print
    #: check is for the Print tab, the filaments for the model, the layers for the sheet and
    #: the cut plane for the 3D view.
    WORKSPACE_PANELS = {
        ("design", "3d"): (PANEL_INFO, PANEL_COLORS, PANEL_OUTLINER, PANEL_SECTION),
        ("design", "2d"): (PANEL_INFO, PANEL_LAYERS),
        ("print", "3d"): (PANEL_INFO, PANEL_MATERIALS, PANEL_PRINT_CHECK, PANEL_SECTION),
        ("laser", "2d"): (PANEL_INFO, PANEL_LAYERS),
        ("cnc", "2d"): (PANEL_INFO, PANEL_LAYERS),
        ("cnc", "3d"): (PANEL_INFO, PANEL_COLORS, PANEL_OUTLINER, PANEL_SECTION),
    }

    def tray_panels(self, workspace=None, mode=None) -> tuple:
        """The English keys of the tray panels of a tab and a view."""
        workspace = workspaces.normal(workspace or self.workspace)
        mode = mode or self.mode
        return self.WORKSPACE_PANELS.get((workspace, mode),
                                         self.WORKSPACE_PANELS[("design", mode)])

    def _show_layers_panel(self, two_d: bool):
        """Only the panels that belong to the tab and the view: filaments and outliner with
        the model, the print check in the Print tab, the layers with the worksheet (and of
        those only the layers of the laser or the mill). Entity Info shows what belongs."""
        if not hasattr(self, "layers_panel"):
            return
        mode = "2d" if two_d else "3d"
        mode_titles = {tr(p) for p in self.tray_panels(mode=mode)}
        for title in list(self.tray.panel_titles) + list(self.tray.extra_titles):
            shown = title in mode_titles
            self.tray.set_panel_shown(title, shown)
            a = self.tray_actions.get(title)
            if a is not None:
                a.setVisible(shown)
        if tr(PANEL_PRINT_CHECK) not in mode_titles and self.tray.is_open(tr(PANEL_PRINT_CHECK)):
            self.print_panel.clear_marks()
        self.layers_panel.refresh()
        self.tray.set_panel_open(tr(PANEL_LAYERS), bool(two_d))
        self.info.refresh()

    # ------------------------------------------------------------ workspaces
    def set_workspace(self, key) -> str:
        """The tab under the viewer: Design, Print (only 3D), Laser (only 2D) or CNC.

        Laser goes to the worksheet, because a laser cuts flat, and Print to the model;
        Design and CNC keep the view that was there. Laser and CNC put their machine next
        to the view, Print its toolbar above it.
        """
        key = self._show_workspace(key)
        views = workspaces.VIEWS[key]
        if self.mode not in views:
            self.set_mode(views[0])
        return key

    def _show_workspace(self, key) -> str:
        """What a workspace shows, without touching the 3D | 2D mode."""
        key = workspaces.normal(key)
        self.workspace = key
        bar = getattr(self, "workspace_bar", None)
        if bar is not None:
            bar.set_key(key)
        switch = workspaces.has_switch(key)
        self.mode_button.setVisible(switch)
        if hasattr(self, "a_sheet"):
            self.a_sheet.setEnabled(switch)
        printing = key == workspaces.PRINT
        if printing:
            self.printing_toolbar().show()
        elif getattr(self, "tb_printing", None) is not None:
            self.tb_printing.hide()
        if not printing and self.plate_choice != plates.ALL:
            # the plate chooser belongs to the Print tab: the other tabs show the whole model
            self.plate_choice = plates.ALL
            self.view.plate = plates.ALL
            self.refresh_plate_box()
        self._show_layers_panel(self.mode == "2d")
        self._show_workspace_toolbars()
        if hasattr(self, "_menu_modes"):
            self._show_mode_menus(self.mode)
        if printing and hasattr(self, "tray"):
            self.tray.set_panel_open(tr(PANEL_PRINT_CHECK), True)
        panel = self.machine_panel(key) if key in workspaces.MACHINES else None
        if panel is not None:
            if self.machine_stack.indexOf(panel) < 0:
                self.machine_stack.addWidget(panel)
            self.machine_stack.setCurrentWidget(panel)
            if not self.machine_stack.isVisible():
                self.machine_stack.show()
                total = max(self.body_split.width(), 2 * MACHINE_PANEL_MIN)
                self.body_split.setSizes([total - MACHINE_PANEL_MIN - 60, MACHINE_PANEL_MIN + 60])
        else:
            self.machine_stack.hide()
        return key

    def printing_toolbar(self):
        """The toolbar of the Print tab: the printer, the check, the bed and the slicers.

        The commands are the ones of the 3D Printing menu; the buttons carry their names,
        because a slicer has no picture that says which one it is. The plate chooser beside them
        says which plate of the model is on the screen (see `volura.plates`).
        """
        bar = getattr(self, "tb_printing", None)
        if bar is None:
            bar = self.tb_printing = QToolBar(tr("Printing"))
            bar.setObjectName("PrintingToolbar")
            bar.setIconSize(QSize(20, 20))
            bar.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
            for a in (self.a_print_setup, self.a_check, None,
                      self.a_orient_print, self.a_drop, self.a_center, self.a_arrange,
                      self.a_arrange_plates, None,
                      self.a_elephant, self.a_mouse_ears, None,
                      self.a_slice, self.a_slice_all, self.a_slice_resin, self.a_print):
                bar.addSeparator() if a is None else bar.addAction(a)
            bar.addSeparator()
            self.plate_label = QLabel(tr("Plate:"))
            bar.addWidget(self.plate_label)
            self.plate_box = QComboBox()
            self.plate_box.setToolTip(tr("Look at one plate of the model, or at all of them; "
                                         "a plate is one bed of the printer, and one slice"))
            self.plate_box.setAccessibleName(tr("Plate"))
            self.plate_box.currentIndexChanged.connect(self._plate_box_chosen)
            bar.addWidget(self.plate_box)
            self.addToolBarBreak(Qt.TopToolBarArea)
            self.addToolBar(Qt.TopToolBarArea, bar)
            self.refresh_plate_box()
        return bar

    # ------------------------------------------------------------ plates
    def current_plate(self) -> int:
        """The plate to work on: the one the Print tab shows, or the first when all are shown."""
        return plates.FIRST if self.plate_choice == plates.ALL else self.plate_choice

    def set_plate(self, plate) -> bool:
        """Look at one plate of the model (`plates.ALL` is every plate at once).

        The parts of the other plates go off the screen and the camera frames this one, so a big
        project is worked on one bed at a time. Returns whether the view changed."""
        want = plates.plate_choice(plate)
        if want == self.plate_choice:
            return False
        self.plate_choice = want
        self.view.set_plate(want)
        self.refresh_plate_box()
        self.view.zoom_extents()
        return True

    def refresh_plate_box(self) -> None:
        """The plate chooser: one row for every plate the model needs, then "All plates"."""
        box = getattr(self, "plate_box", None)
        if box is None:
            return
        bed = self.settings.bed_size
        top = plates.plate_count(self.doc, bed)
        if self.plate_choice != plates.ALL:
            top = max(top, self.plate_choice)
        box.blockSignals(True)
        box.clear()
        for plate in range(plates.FIRST, top + 1):
            box.addItem(str(plate), plate)
        box.addItem(tr("All plates"), plates.ALL)
        at = box.count() - 1 if self.plate_choice == plates.ALL else max(
            0, min(box.count() - 2, self.plate_choice - plates.FIRST))
        box.setCurrentIndex(at)
        self.plate_choice = box.itemData(at)
        self.view.plate = self.plate_choice
        box.blockSignals(False)
        box.setVisible(plates.plate_count(self.doc, bed) > plates.FIRST)
        if hasattr(self, "plate_label"):
            self.plate_label.setVisible(box.isVisible())

    def _plate_box_chosen(self, _index) -> None:
        """The plate chooser picked another plate (or "All plates")."""
        box = getattr(self, "plate_box", None)
        if box is not None:
            self.set_plate(box.currentData())

    def sync_plates(self) -> None:
        """Keep `g.meta["plate"]` in step with where the groups stand, and the chooser with them.

        A plate follows from where a part stands, so nothing here can go out of sync: this only
        refreshes the cache a file keeps and the rows of the chooser. Undo says `changed` too, so
        a part that moves back by undo takes its plate number back with it."""
        plates.sync_meta(self.doc, self.settings.bed_size)
        self.refresh_plate_box()

    def stamp_plates(self) -> None:
        """Write the plate every group stands on into its meta, just before a file is written.

        A change through a command does this already (`sync_plates`); this is the net underneath
        the saves, so a file can never hold a plate that disagrees with where the part stands."""
        plates.sync_meta(self.doc, self.settings.bed_size)

    def mill3d_toolbar(self):
        """The toolbar of 3D milling: only in the CNC tab, and only with the model on the
        screen, because a gantry router with three axes follows the worksheet instead.
        """
        bar = getattr(self, "tb_mill3d", None)
        if bar is None:
            bar = self.tb_mill3d = QToolBar(tr("3D Milling"))
            bar.setObjectName("Mill3DToolbar")
            bar.setIconSize(QSize(20, 20))
            bar.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
            bar.addAction(self.a_mill3d)
            bar.addAction(self.a_cam_workspace)
            self.addToolBarBreak(Qt.TopToolBarArea)
            self.addToolBar(Qt.TopToolBarArea, bar)
        return bar

    def machine_panel(self, key):
        """The machine on its cable of a workspace, made the first time it is asked for.

        One per workspace and per Volura: a job that runs is not lost by looking at
        another tab, and the laser and the mill each keep their own port and settings.
        """
        from .laser_window import LaserWindow
        attr = "_laser_controller" if key == workspaces.LASER else "_cnc_controller"
        panel = getattr(self, attr, None)
        if panel is None:
            panel = LaserWindow(self, kind="cnc" if key == workspaces.CNC else "laser")
            setattr(self, attr, panel)
        return panel

    def toggle_sheet_mode(self, checked=None):
        """View > 2D Worksheet and the button at the bottom right of the status bar."""
        want = "2d" if (self.mode == "3d" if checked is None else bool(checked)) else "3d"
        return self.set_mode(want)

    def zoom_extents(self):
        """Zoom Extents: the model in the 3D view, the drawing on the worksheet."""
        (self.sheet_view if self.mode == "2d" else self.view).zoom_extents()

    def active_view(self):
        """The view that belongs to the current mode: the 3D view or the worksheet."""
        return self.sheet_view if self.mode == "2d" else self.view

    def _show_mode_toolbars(self, changed=True):
        """In 2D the 3D toolbars make way for those of the worksheet; going back restores all.

        What was visible is only remembered when entering 2D: a second set_mode("2d") (for
        example from Sheet… or the box generator) would otherwise remember the hidden state
        and leave the toolbars away on return.
        """
        if not hasattr(self, "tb_sheet"):
            return
        if self.mode == "2d":
            if changed or not getattr(self, "_hidden_3d_toolbars", None):
                self._hidden_3d_toolbars = {bar: not bar.isHidden()
                                            for bar in self._toolbars_3d()}
            for bar, shown in self._hidden_3d_toolbars.items():
                if shown:
                    bar.hide()
            for bar in self._sheet_toolbars():
                bar.show()
        else:
            for bar in self._sheet_toolbars():
                bar.hide()
            for bar, shown in getattr(self, "_hidden_3d_toolbars", {}).items():
                if shown:
                    bar.show()
            self._hidden_3d_toolbars = {}

    def _toolbars_3d(self):
        return [bar for bar in (getattr(self, "tb_main", None), getattr(self, "tb_tools", None),
                                getattr(self, "tb_print", None)) if bar is not None]

    def _enable_3d_tools(self, enabled: bool):
        """The 3D tools and what goes with them are out of reach in 2D."""
        for a in list(self.tool_actions.values()) + [self.a_delete, self.a_sel_all,
                                                     self.a_sel_none, self.a_hide, self.a_lock]:
            a.setEnabled(enabled)
        if not enabled:
            for a in self.tool_actions.values():
                a.setChecked(False)
        else:
            self.on_tool_changed(self.view.tool.name if self.view.tool else "select")

    def act(self, text, slot, shortcut=None, icon_name=None, checkable=False, tip=None):
        a = QAction(text, self)
        if icon_name:
            a.setIcon(icon(icon_name))
        keys = [shortcut] if isinstance(shortcut, str) else list(shortcut or [])
        if keys:
            a.setShortcuts([QKeySequence(k) for k in keys])
        if checkable:
            a.setCheckable(True)
        self.tool_tip(a, tip or text)     # the key behind the text is the one it has now
        a.triggered.connect(slot)
        self.addAction(a)
        return a

    def stub(self, text, shortcut=None, icon_name=None):
        """Disabled placeholder action for a SketchUp feature Volura does not have yet."""
        a = self.act(text, lambda checked=False: None, shortcut, icon_name)
        a.setProperty(TIP_BASE, "")       # no key behind it: there is nothing to call
        a.setToolTip(tr("Not available yet"))
        a.setStatusTip(tr("Not available yet"))
        a.setEnabled(False)
        return a

    def tool_act(self, text, name, shortcut=None, icon_name=None, tip=None):
        """Action that selects a drawing tool; also reachable as self.tool_actions[name]."""
        a = self.act(text, lambda checked=False, n=name: self.set_tool(n), shortcut, icon_name,
                     checkable=True, tip=tip)
        self.tool_actions[name] = a
        return a

    def face_style_act(self, text, value):
        """One choice of the exclusive View > Face Style group."""
        a = self.act(text, lambda checked=False, v=value: self.set_face_style(v), None, None,
                     checkable=True)
        a.setChecked(self.settings.face_style == value)
        self.face_style_group.addAction(a)
        self.face_style_actions[value] = a
        return a

    @staticmethod
    def fill(menu, items):
        for a in items:
            if a is None:
                menu.addSeparator()
            elif isinstance(a, QMenu):
                menu.addMenu(a)
            else:
                menu.addAction(a)

    def _build_actions(self):
        A = self.act
        self.a_new = A(tr("&New"), self.file_new, "Ctrl+N", "new")
        self.a_open = A(tr("&Open"), self.file_open, "Ctrl+O", "open")
        self.a_save = A(tr("&Save"), self.file_save, "Ctrl+S", "save")
        self.a_save_as = A(tr("Save &As"), self.file_save_as)
        self.a_save_copy = A(tr("Save a Cop&y As"), self.file_save_copy_as)
        self.a_import = A(tr("&Import…"), self.file_import)
        self.a_import_picture = A(
            tr("Picture…"), lambda checked=False: self.import_picture_to_sheet(), None, None,
            False, tr("Put a photograph or a logo on the worksheet to engrave it"))
        self.a_trace_photo = A(
            tr("Trace Tools on Photo…"), lambda checked=False: self.trace_tools_from_photo(),
            None, None, False,
            tr("Photograph the tools on a sheet of A4 or Letter paper and trace them as closed "
               "outlines at the size they have, for a tool insert or a cookie cutter"))
        self.a_exp_stl = A(tr("&3D Model (STL)…"), self.export_stl, None, "stl")
        self.a_exp_3mf = A(tr("&Multicolor 3MF…"), self.export_3mf, None, "3mf")
        self.a_exp_colors = A(tr("STL per &Color…"), self.export_stl_colors)
        self.a_exp_obj = A(tr("3D Model with &Colors (OBJ)…"), self.export_obj)
        self.a_exp_step = A(tr("CAD Model (S&TEP)…"), self.export_step, None, None, False,
                            tr("The parts as solids with flat faces, for Fusion, FreeCAD, "
                               "SolidWorks or Onshape"))
        self.a_exp_svg2d = A(tr("2D Vector (&SVG)…"), lambda checked=False: self.export_vector("svg"))
        self.a_exp_dxf2d = A(tr("2D Vector (&DXF)…"), lambda checked=False: self.export_vector("dxf"))
        self.a_exp_gcode = A(tr("G-code for a GRBL Laser (.gcode)…"),
                             lambda checked=False: self.export_sheet("gcode"))
        self.a_exp_mill = A(tr("G-code for a Mill (.nc)…"),
                            lambda checked=False: self.export_sheet("mill"))
        self.a_exp_vinyl = A(tr("HPGL for a vinyl cutter (.plt)…"),
                             lambda checked=False: self.export_sheet("vinyl"))
        self.a_exp_pen = A(tr("Pen Plotter (.plt / .gcode)…"),
                           lambda checked=False: self.export_sheet("pen"))
        self.a_exp_mill3d = A(tr("G-code for a Mill from the Model (.nc)…"),
                              lambda checked=False: self.mill3d_job(), None, None, False,
                              tr("Roughing and finishing of the 3D model for a mill, "
                                 "with the stock around it"))
        self.a_print_setup = A(tr("Printer Set&up…"), lambda checked=False: self.print_setup())
        self.a_check = A(tr("Print &Check"), self.print_check, "F5", "check")
        self.a_print = A(tr("&Print"), self.export_3mf, "Ctrl+P", "3mf")
        self.a_slice = A(tr("S&lice…"), lambda checked=False: self.slice_dialog(), None, None,
                         False, tr("Slice the parts for your printer and save the G-code"))
        self.a_slice_resin = A(tr("Slice for &Resin…"),
                               lambda checked=False: self.resin_slice_dialog(), None, None, False,
                               tr("Supports and layer images for a resin (MSLA) printer"))
        self.a_slice_all = A(tr("Slice all &Plates…"),
                             lambda checked=False: self.slice_all_dialog(), None, None, False,
                             tr("One G-code for every plate of the model, in a folder, with a "
                                "table of what each plate takes"))
        self.a_quit = A(tr("E&xit"), self.close, "Ctrl+Q")

        self.a_undo = A(tr("&Undo"), self.undo, ["Alt+Backspace", "Ctrl+Z"], "undo")
        self.a_redo = A(tr("&Redo"), self.redo, "Ctrl+Y", "redo")
        self.a_cut = A(tr("Cu&t"), self.cut, ["Shift+Del", "Ctrl+X"])
        self.a_copy = A(tr("&Copy"), self.copy, "Ctrl+C")
        self.a_paste = A(tr("&Paste"), self.paste, "Ctrl+V")
        self.a_paste_loc = A(tr("Paste &In Place"), self.paste_at_location)
        self.a_delete = A(tr("&Delete"), self.delete, "Del")
        self.a_erase_guides = A(tr("Delete Guid&es"), self.erase_guides)
        self.a_sel_all = A(tr("Select &All"), self.select_all, "Ctrl+A")
        self.a_sel_none = A(tr("Select None"), self.select_none, "Ctrl+T")
        self.a_hide = A(tr("&Hide"), self.hide_selected)
        self.a_unhide_sel = A(tr("&Selected"), self.unhide_selected)
        self.a_unhide_last = A(tr("&Last"), self.unhide_last)
        self.a_unhide = A(tr("&All"), self.unhide_all)
        self.a_lock = A(tr("Loc&k"), self.lock_selected)
        self.a_unlock = A(tr("Unl&ock"), self.unlock_selected)
        self.a_unlock_sel = A(tr("&Selected"), self.unlock_selected)
        self.a_unlock_all = A(tr("&All"), self.unlock_all)
        self.a_cut_face_model = A(tr("With &Model"), lambda checked=False: self.intersect_faces(True),
                                  None, "cut_faces", False,
                                  tr("Intersection lines of the selection with the rest of the model"))
        self.a_cut_face_sel = A(tr("With &Selection"), lambda checked=False: self.intersect_faces(False),
                                None, "cut_faces", False,
                                tr("Intersection lines between the selected items"))
        self.a_component = A(tr("Make Co&mponent"), self.make_group, "G")
        self.a_group = A(tr("Make &Group"), self.make_group)
        self.a_close_group = A(tr("Clo&se Group/Component"), self.close_group)
        self.a_explode = A(tr("E&xplode Group"), self.explode_group)
        self.a_edit_group = A(tr("&Edit Group"), self.edit_group)

        for name, label, ic, sc in TOOL_INFO:
            a = A(tr(label), lambda checked=False, n=name: self.set_tool(n), sc, ic, checkable=True)
            a.setProperty(SOURCE_TEXT, label)     # the English label: the key of its shortcut
            self.tool_actions[name] = a

        self.a_freehand = self.tool_act(tr("&Freehand"), "freehand", None, "freehand")
        self.a_arc = self.tool_act(tr("&Arc"), "arc", None, "arc")
        self.a_arc2 = self.tool_act(tr("&2 Point Arc"), "arc2", "A", "arc2")
        self.a_arc3 = self.tool_act(tr("&3 Point Arc"), "arc3", None, "arc3")
        self.a_pie = self.tool_act(tr("&Pie"), "pie", None, "pie")
        self.a_rotrect = self.tool_act(tr("R&otated Rectangle"), "rotrect", None, "rotrect")
        self.a_box = A(tr("&Box…"), lambda checked=False: self.insert_primitive("box"))
        self.a_cylinder = A(tr("&Cylinder…"), lambda checked=False: self.insert_primitive("cylinder"))
        self.a_cone = A(tr("C&one…"), lambda checked=False: self.insert_primitive("cone"))
        self.a_sphere = A(tr("&Sphere…"), lambda checked=False: self.insert_primitive("sphere"))
        self.a_torus = A(tr("&Torus…"), lambda checked=False: self.insert_primitive("torus"))
        # ---- 3D text
        self.a_text3d = A(tr("3D Text…"), lambda checked=False: self.text3d_dialog(), None,
                          "text3d", False,
                          tr("Add a part made of letters to the model: your text in the font, "
                             "the height and the depth you choose, standing on the bed"))
        # ---- text or a logo on a face of a part
        self.a_face_text = A(tr("Text or Logo on &Face…"),
                             lambda checked=False: self.face_text_dialog(), None,
                             "face_text", False,
                             tr("Raise text or an SVG or DXF drawing on a flat face of a part, or "
                                "engrave it in that face: select one flat face of a part first"))
        # ---- a texture on a face of a part
        self.a_face_texture = A(tr("Texture on Face…"),
                                lambda checked=False: self.face_texture_dialog(), None,
                                "face_texture", False,
                                tr("Cut knurling, ribs or dimples into a flat face of a part, or "
                                   "raise them on it: select one flat face of a part first"))
        self.a_face_texture.setEnabled(False)
        # ---- text wrapped around the side of a round part
        self.a_wrap_text = A(tr("Text on Curved Face…"),
                             lambda checked=False: self.wrap_text_dialog(), None,
                             "wrap_text", False,
                             tr("Wrap text or the closed shapes of the worksheet around the side "
                                "of a cylinder or a cone of a part, raised or engraved: select "
                                "one face on the side of a round part first"))
        self.a_wrap_text.setEnabled(False)
        # ---- the Z seam of one part on its own
        self.a_seam = A(tr("Seam Position…"), lambda checked=False: self.seam_position_dialog(),
                        None, None, False,
                        tr("Where the thin vertical line of the print sits on one part: the "
                           "choices of the Seam of the slice dialog, plus the selected face"))
        self.a_seam.setEnabled(False)

        self.a_extents = A(tr("Zoom Extents"), self.zoom_extents, ["Ctrl+Shift+E", "Shift+Z"],
                           "zoom_extents")
        self.views = {}
        for key, label, ic in (("top", tr("Top"), "view_top"), ("bottom", tr("Bottom"), "view_top"),
                               ("front", tr("Front"), "view_front"), ("back", tr("Back"), "view_back"),
                               ("left", tr("Left"), "view_left"), ("right", tr("Right"), "view_right"),
                               ("iso", tr("Iso"), "view_iso")):
            self.views[key] = A(label, lambda checked=False, k=key: self.view.set_view(k), None, ic)
        self.a_prev_view = A(tr("&Previous"), self.camera_prev)
        self.a_next_view = A(tr("&Next"), self.camera_next)
        self.a_prev_view.setEnabled(self.view.can_prev_camera())
        self.a_next_view.setEnabled(self.view.can_next_camera())
        self.a_ortho = A(tr("Parallel Projection"), lambda checked=False: self.apply_projection(),
                         None, "ortho", checkable=True)
        self.a_persp = A(tr("P&erspective"), lambda checked=False: self.apply_projection(), None, None,
                         checkable=True)
        proj = QActionGroup(self)
        proj.setExclusive(True)
        proj.addAction(self.a_ortho)
        proj.addAction(self.a_persp)
        self.a_persp.setChecked(True)
        self.a_fov = A(tr("&Field of View"), self.camera_fov)
        self.a_zoom_window = A(tr("Zoom &Window"), self.camera_zoom_window, "Ctrl+Shift+W")

        self.a_toolbars = A(tr("&Toolbars"), self.show_toolbar_dialog)
        self.a_hidden_geometry = A(tr("Hidden &Geometry"), self.toggle_show_hidden, None, None,
                                   checkable=True)
        self.a_hidden_geometry.setChecked(self.settings.show_hidden)
        self.a_guides = A(tr("G&uides"), self.toggle_guides, None, None, checkable=True)
        self.a_guides.setChecked(self.settings.show_guides)
        self.a_grid = A(tr("Print Bed"), self.toggle_grid, None, None, checkable=True)
        self.a_grid.setChecked(self.settings.show_grid)
        self.a_axes = A(tr("&Axes"), self.toggle_axes, None, None, checkable=True)
        self.a_axes.setChecked(self.settings.show_axes)
        self.a_view_cube = A(tr("View Cube"), self.toggle_view_cube, None, None, checkable=True,
                             tip=tr("The cube in the corner of every 3D view: click a face, "
                                    "edge or corner to look from there"))
        self.a_view_cube.setChecked(self.settings.show_view_cube)
        self.a_edges = A(tr("&Edges"), self.toggle_edges, None, None, checkable=True)
        self.a_edges.setChecked(self.settings.show_edges)
        self.a_back_edges = A(tr("&Back Edges"), self.toggle_back_edges, "K", None,
                              checkable=True)
        self.a_back_edges.setChecked(self.settings.back_edges)
        self.a_xray = A(tr("&X-ray"), self.toggle_xray, "Alt+X", "xray", checkable=True)
        self.a_xray.setChecked(self.settings.xray)
        self.a_overhangs = A(tr("Overhangs"), self.toggle_overhangs, None, None, checkable=True,
                             tip=tr("Mark the faces that hang over too far to print without support"))
        self.a_overhangs.setChecked(self.settings.show_overhangs)
        self.a_thin_walls = A(tr("Thin Walls"), self.toggle_thin_walls, None, None,
                              checkable=True,
                              tip=tr("Mark the faces of walls thinner than your printer can make"))
        self.a_thin_walls.setChecked(self.settings.show_thin_walls)
        self.a_tight_fits = A(tr("Tight Fits"), self.toggle_tight_fits, None, None,
                              checkable=True,
                              tip=tr("Mark the faces that come closer to another part than "
                                     "the clearance of your printer, from 3D Printing > "
                                     "Clearance Test"))
        self.a_tight_fits.setChecked(self.settings.show_tight_fits)
        self.a_collisions = A(tr("Collisions"), self.toggle_collisions, None, "collisions",
                              checkable=True,
                              tip=tr("Draw in red what two parts of the model have in common: "
                                     "the material that has to move"))
        self.a_collisions.setChecked(self.settings.show_collisions)
        self.a_section = A(tr("Section"), self.toggle_section, None, None, checkable=True,
                           tip=tr("Cut the view open with a plane you can move; the model "
                                  "itself stays as it is"))
        self.a_section.setChecked(self.settings.section_on)
        self.face_style_group = QActionGroup(self)
        self.face_style_group.setExclusive(True)
        self.face_style_actions = {}
        self.a_wireframe = self.face_style_act(tr("&Wireframe"), WIREFRAME)
        self.a_hidden_lines = self.face_style_act(tr("&Hidden Line"), HIDDENLINE)
        self.a_shaded = self.face_style_act(tr("&Shaded"), SHADED)
        self.a_monochrome = self.face_style_act(tr("&Monochrome"), MONOCHROME)
        self.a_hide_rest = A(tr("Hide &Rest of Model"), self.toggle_hide_rest, None, None,
                             checkable=True)
        self.a_hide_rest.setChecked(self.settings.hide_rest)

        self.a_union = A(tr("Union"), lambda checked=False: self.solid_op("union"), None, "union")
        self.a_subtract = A(tr("Subtract"), lambda checked=False: self.solid_op("subtract"), None,
                            "subtract")
        self.a_intersect = A(tr("Intersect"), lambda checked=False: self.solid_op("intersect"), None,
                             "intersect")
        self.a_trim = A(tr("&Trim"), lambda checked=False: self.trim_solids(), None, "trim",
                        False, tr("Trim the second group with the first (B = B - A)"))
        self.a_split = A(tr("Split"), self.split_parts)
        self.a_follow_me = self.tool_act(tr("&Follow Me"), "followme", None, "followme")
        self.a_shell = A(tr("&Outer Shell"), self.outer_shell, None, "shell",
                         False, tr("Keep only the outside of the selected groups"))
        self.a_simplify = A(tr("Simplify &Model…"), self.simplify_model, None, None,
                            False, tr("Fewer triangles on the selected groups, within a chosen deviation"))
        self.a_protractor = self.tool_act(tr("&Protractor"), "protractor")
        self.a_wall_probe = self.tool_act(tr("&Wall Thickness"), "wall_probe", None, "wall_probe",
                                          tr("Click a face and read how thick the material is there"))
        self.a_drop = A(tr("Drop to Bed"), self.drop_to_bed, "Ctrl+B", "bed")
        self.a_center = A(tr("Center on Bed"), self.center_on_bed)
        self.a_arrange = A(tr("Arrange on Bed"), self.arrange_on_bed, None, None, False,
                           tr("Lay the groups side by side on the print bed, without overlapping"))
        self.a_arrange_plates = A(tr("Arrange on Plates"), self.arrange_on_plates, None, None,
                                  False,
                                  tr("Spread the groups over as many print beds as they need, "
                                     "without overlapping"))

        self.a_thread = A(tr("Thread..."), lambda checked=False: self.thread_dialog(), None, "thread",
                          False, tr("Add a screw thread or make a bolt or nut (ISO metric)"))
        self.a_thread_ext = A(tr("External Thread on Cylinder..."),
                              lambda checked=False: self.thread_dialog("external"), None, "thread_ext")
        self.a_thread_int = A(tr("Internal Thread in Hole..."),
                              lambda checked=False: self.thread_dialog("internal"), None, "thread_int")
        self.a_thread_bolt = A(tr("New Bolt..."),
                               lambda checked=False: self.thread_dialog("bolt"), None, "bolt")
        self.a_thread_nut = A(tr("New Nut or Sleeve..."),
                              lambda checked=False: self.thread_dialog("nut"), None, "nut")
        self.a_screw_hole = A(tr("Screw Hole…"),
                              lambda checked=False: self.screw_hole_dialog(), None, None, False,
                              tr("A printable hole for a metric screw: straight, with a "
                                 "counterbore, a countersunk head or a nut pocket"))
        self.a_clearance_test = A(tr("Clearance Test…"),
                                  lambda checked=False: self.clearance_test_dialog(), None, None,
                                  False,
                                  tr("A small test print that shows which clearance fits your "
                                     "printer: a row of holes with a loose pin"))
        self.a_overhang_test = A(tr("Overhang Test…"),
                                 lambda checked=False: self.overhang_test_dialog(), None, None,
                                 False,
                                 tr("A small test print that shows up to which angle your "
                                    "printer prints an overhang without support"))
        self.a_calibration_cube = A(tr("Calibration Cube…"),
                                    lambda checked=False: self.calibration_cube_dialog(), None,
                                    "calibration_cube", False,
                                    tr("A cube with the axes engraved in its faces: measure it "
                                       "with a caliper to see if your printer is to size"))
        self.a_bridge_test = A(tr("Bridge Test…"),
                               lambda checked=False: self.bridge_test_dialog(), None,
                               "bridge_test", False,
                               tr("A row of bridges over gaps that grow wider: print it and "
                                  "read how far your printer bridges without support"))
        self.a_stringing_test = A(tr("Stringing Test…"),
                                  lambda checked=False: self.stringing_test_dialog(), None,
                                  "stringing_test", False,
                                  tr("Thin towers the nozzle travels between: print it and see "
                                     "whether your printer leaves strings between them"))
        self.a_first_layer_test = A(tr("First Layer Test…"),
                                    lambda checked=False: self.first_layer_test_dialog(), None,
                                    "first_layer_test", False,
                                    tr("Thin squares in the corners and the middle of the bed: "
                                       "print them and see whether your bed is level"))
        self.a_temperature_tower = A(tr("Temperature Tower…"),
                                     lambda checked=False: self.temperature_tower_dialog(), None,
                                     "temperature_tower", False,
                                     tr("A stack of segments, one per nozzle temperature: print it "
                                        "and see how your printer behaves at every temperature"))
        self.a_pressure_advance_test = A(tr("Pressure Advance Test…"),
                                         lambda checked=False: self.pressure_advance_test_dialog(),
                                         None, "pressure_advance_test", False,
                                         tr("A hollow tower whose segments print with a rising "
                                            "pressure advance value: print it and read which value "
                                            "gives sharp corners"))
        self.a_flow_rate_test = A(tr("Flow Rate Test…"),
                                  lambda checked=False: self.flow_rate_test_dialog(), None, None,
                                  False,
                                  tr("A row of pads, one per material flow: print it and see which "
                                     "flow gives a smooth, closed top surface"))
        self.a_max_speed_test = A(tr("Max Speed Test…"),
                                  lambda checked=False: self.max_speed_test_dialog(), None,
                                  "max_speed_test", False,
                                  tr("A single-walled tube whose segments print at a rising "
                                     "volumetric flow: print it and read the flow where your "
                                     "hotend runs out of melt"))
        self.a_retraction_test = A(tr("Retraction Test…"),
                                   lambda checked=False: self.retraction_test_dialog(), None,
                                   "retraction_test", False,
                                   tr("Two thin towers whose bands each travel with a longer "
                                      "retraction: print it and read which retraction keeps your "
                                      "printer's travels clean"))
        self.a_calibrate_filament = A(tr("Calibrate Filament…"),
                                      lambda checked=False: self.calibrate_filament_dialog(),
                                      None, None, False,
                                      tr("The five calibration prints of one filament on one "
                                         "printer, walked in order: what you read off them is what "
                                         "File > Slice prints with afterwards"))

        self.a_cutplane = self.tool_act(tr("Cut"), "cutplane", None, "cutplane")
        self.a_cut_join = A(tr("Cut and Join..."), lambda checked=False: self.cut_join_dialog(),
                            None, "cut_join", False,
                            tr("Cut the model at a plane and make pins, holes or a dovetail"))
        self.a_fillet = self.tool_act(
            tr("Fillet"), "fillet", None, "fillet",
            tr("Click edges and type a radius: a convex or concave rounding"))
        self.a_chamfer = self.tool_act(
            tr("Chamfer"), "chamfer", None, "chamfer",
            tr("Click edges and type a distance: a bevel along the edge"))
        self.a_support_blocker = A(tr("Add Support Blocker"),
                                   lambda checked=False: self.add_support_blocker(), None, None,
                                   False,
                                   tr("A cube that keeps the support of the print out of the space "
                                      "it hangs over; the slicer never prints it"))
        self.a_support_enforcer = A(tr("Add Support Enforcer"),
                                    lambda checked=False: self.add_support_enforcer(), None, None,
                                    False,
                                    tr("A cube that becomes support where it touches a part, even "
                                       "when the print has support switched off"))
        self.a_modifier_volume = A(tr("Add Modifier Volume"),
                                   lambda checked=False: self.add_modifier_volume(), None, None,
                                   False,
                                   tr("A cube the parts inside it slice with the settings of their "
                                      "own, e.g. solid plastic around a screw hole"))
        self.a_elephant = A(tr("Elephant Foot Chamfer…"),
                            lambda checked=False: self.elephant_foot_chamfer(), None, None, False,
                            tr("A small chamfer along the bottom edges, so the first printed "
                               "layer does not stick out"))
        self.a_mouse_ears = A(tr("Mouse Ears…"),
                              lambda checked=False: self.mouse_ears_dialog(), None, None, False,
                              tr("Thin discs on the bed under the sharp bottom corners of a "
                                 "part, so those corners do not lift while printing"))
        self.a_lattice = A(tr("Lattice Infill…"),
                           lambda checked=False: self.lattice_dialog(), None, None, False,
                           tr("A gyroid sheet of plastic inside a shell of the part, so it "
                              "prints with a fraction of the filament"))
        self.a_orient_print = A(tr("Orient for Printing"),
                                lambda checked=False: self.orient_for_printing(), None, None,
                                False,
                                tr("Turn every part so that it stands on the face that needs "
                                   "the least support, like the auto-orient of a slicer"))

        self.a_prefs = A(tr("&Preferences"), self.preferences)
        self.a_model_info = A(tr("&Model Info"), lambda checked=False: self.model_info())
        self.a_printer_status = A(tr("Printer &Status"),
                                  lambda checked=False: self.printer_status(), None, None,
                                  False,
                                  tr("What every printer on the network is doing right now"))
        self.a_bed_mesh = A(tr("Bed &Mesh…"), lambda checked=False: self.bed_mesh(), None, None,
                            False,
                            tr("How flat the bed of a Klipper printer is, point by point"))
        self.a_spools = A(tr("&Spools…"), lambda checked=False: self.spools(), None, None,
                          False,
                          tr("The filament on every spool on your shelf, so a print does not "
                             "run out halfway"))
        self.a_print_history = A(tr("Print &History…"),
                                 lambda checked=False: self.print_history(), None, None, False,
                                 tr("What you printed and what it took, so a print that went "
                                    "well can go on the bed again"))
        self.a_print_queue = A(tr("Print &Queue…"),
                               lambda checked=False: self.print_queue(), None, None, False,
                               tr("The prints that wait for the first printer that is free"))
        self.a_welcome = A(tr("&Welcome to Volura"), self.show_welcome)
        self.a_updates = A(tr("Check for &Updates…"), lambda checked=False: self.check_for_updates())
        self.a_help = A(tr("&Keyboard Shortcuts"), self.show_help, "F1")
        self.a_sponsor = A(tr("&Sponsor Volura…"), lambda checked=False: self.open_sponsor_page(),
                           None, None, False,
                           tr("Support the mission to build more open source software and keep "
                              "releasing improvements"))
        self.a_about = A(tr("&About Volura"), self.about)

        # ---- the 2D worksheet
        self.a_sheet = A(tr("2D &Worksheet"), self.toggle_sheet_mode, "Ctrl+Shift+2", None,
                         checkable=True, tip=tr("Drawing in 2D for laser cutter and mill"))
        self.a_to_sheet = A(tr("Copy to 2D &Worksheet…"), self.copy_to_sheet, None, None, False,
                            tr("Selected faces, top view or section to the worksheet"))
        self.a_to_laser = A(tr("To &Laser or Mill…"), self.send_selection_to_sheet, None, "to_laser",
                            False, tr("Put the selected faces or plates on a layer of the worksheet "
                                      "to cut, engrave or mill them"))
        self.a_job_estimate = A(tr("Job Estimate…"),
                                lambda checked=False: self.job_estimate_dialog(), None,
                                "job_estimate", False,
                                tr("How long the laser takes for the worksheet and how many "
                                   "metres it cuts"))
        self.a_laser_controller = A(tr("Laser Controller…"),
                                    lambda checked=False: self.laser_controller(), None, None,
                                    False,
                                    tr("Drive the laser on the serial port yourself: jog, "
                                       "origin, overrides and the job"))
        self.a_cnc_controller = A(tr("CNC Controller…"),
                                  lambda checked=False: self.set_workspace(workspaces.CNC),
                                  None, None, False,
                                  tr("Drive a mill on the serial port yourself: jog, the "
                                     "origin of the work, overrides and a G-code job"))
        self.a_mill3d = A(tr("3D Mill Job…"), lambda checked=False: self.mill3d_job(),
                          None, None, False,
                          tr("Rough and finish the 3D model on a mill, also on both sides "
                             "of a 4th axis that is turned by hand"))
        self.a_mill3d.setVisible(False)     # the tab says where it belongs
        self.a_cam_workspace = A(tr("CAM Workspace…"),
                                 lambda checked=False: self.cam_workspace(), None, None, False,
                                 tr("The stock, the cutters and the passes of a mill job, kept "
                                    "with the model"))
        self.a_cam_workspace.setVisible(False)     # the tab says where it belongs
        self.a_sheet_to_model = A(tr("Parts to &3D Model"), self.sheet_to_model, None, "to_model",
                                  False, tr("Put what is cut into the 3D model as plates with the "
                                            "sheet thickness"))
        self.a_update_links = A(tr("&Update Links"), self.update_links, None, None, False,
                                tr("Carry a shape that changed on one side to the other, in both "
                                   "directions"))
        self.a_unlink = A(tr("&Unlink"), self.unlink, None, None, False,
                          tr("Remove the links of the selected parts and outlines"))
        for name, label, tip in SHEET_TOOL_INFO:
            self.sheet_tool_act(tr(label), name, tip).setProperty(SOURCE_TEXT, label)
        self.a_mirror_h = A(tr("Flip &Horizontally"),
                            lambda checked=False: self.sheet_view.mirror(True), None, "mirror_h",
                            False, tr("Swap left and right around the center of the selection"))
        self.a_mirror_v = A(tr("Flip &Vertically"),
                            lambda checked=False: self.sheet_view.mirror(False), None, "mirror_v",
                            False, tr("Swap top and bottom around the center of the selection"))
        # ---- the Edit menu of the worksheet (the keys work on the worksheet itself)
        self.a_sheet_delete = A(tr("&Delete"),
                                lambda checked=False: self.sheet_view.delete_selected(), None,
                                None, False, tr("Delete the selected outlines (Del)"))
        self.a_sheet_sel_all = A(tr("Select &All"),
                                 lambda checked=False: self.sheet_view.select_all(), None, None,
                                 False, tr("Select everything on the worksheet (Ctrl+A)"))
        self.a_sheet_sel_none = A(tr("Select None"),
                                  lambda checked=False: self.sheet_view.clear_selection(), None,
                                  None, False, tr("Clear the selection on the worksheet"))
        # ---- operations on the selection of the 2D worksheet
        self.a_sheet_union = A(tr("Union Outlines"),
                               lambda checked=False: self.sheet_op("union"), None, "union", False,
                               tr("The selected closed outlines as one shape"))
        self.a_sheet_subtract = A(tr("Subtract Outlines"),
                                  lambda checked=False: self.sheet_op("subtract"), None, "subtract",
                                  False, tr("The first selected path minus the rest"))
        self.a_sheet_intersect = A(tr("Intersect Outlines"),
                                   lambda checked=False: self.sheet_op("intersect"), None,
                                   "intersect", False, tr("Only what all outlines have in common"))
        self.a_sheet_join = A(tr("Join Lines"),
                              lambda checked=False: self.sheet_view.join_selected(), None, "join",
                              False, tr("Make loose segments into polylines and shapes"))
        self.a_sheet_split = A(tr("Split into Segments"),
                               lambda checked=False: self.sheet_view.split_selected(), None, "split",
                               False, tr("Make every segment of the selection separate"))
        self.a_sheet_align = A(tr("Align…"), lambda checked=False: self.sheet_view.align_selected("left"),
                               None, "align", False,
                               tr("Line up the selection left, center, right, top or bottom"))
        self.sheet_align_actions = {}
        for mode, label, tip in (
                ("left", tr("Align Left"), tr("Align the selection to the left")),
                ("center", tr("Align Center"), tr("Center the selection")),
                ("right", tr("Align Right"), tr("Align the selection to the right")),
                ("top", tr("Align Top"), tr("Align the selection to the top")),
                ("bottom", tr("Align Bottom"), tr("Align the selection to the bottom"))):
            self.sheet_align_actions[mode] = A(
                label, lambda checked=False, m=mode: self.sheet_view.align_selected(m), None,
                None, False, tip)
        self.a_sheet_distribute = A(tr("Distribute…"),
                                    lambda checked=False: self.sheet_view.distribute_selected("x"),
                                    None, "distribute", False,
                                    tr("Put the same spacing throughout the selection"))
        self.sheet_distribute_actions = {
            "x": A(tr("Distribute Horizontally"),
                   lambda checked=False: self.sheet_view.distribute_selected("x"), None, None,
                   False, tr("Space the centers evenly horizontally")),
            "y": A(tr("Distribute Vertically"),
                   lambda checked=False: self.sheet_view.distribute_selected("y"), None, None,
                   False, tr("Space the centers evenly vertically")),
        }
        self.a_sheet_duplicate = A(tr("Duplicate in Row or Grid…"),
                                   lambda checked=False: self.sheet_view.duplicate_dialog(), None,
                                   "duplicate", False,
                                   tr("Place copies of the selection at a fixed spacing"))
        self.a_sheet_duplicate_circle = A(
            tr("Duplicate in a Circle…"),
            lambda checked=False: self.sheet_view.duplicate_circle_dialog(), None, "duplicate",
            False, tr("Place copies of the selection around a centre"))
        self.a_sheet_grid = A(tr("Snap to Grid"), self.set_sheet_grid_snap, None, "grid",
                              checkable=True, tip=tr("Pull the cursor to grid intersections"))
        self.a_sheet_grid.setChecked(True)
        self.a_sheet_round = A(tr("Rounded Corners on Offset"), self.set_sheet_round_join, None,
                               "round_join", checkable=True,
                               tip=tr("Offsets with round corners (off) or sharp corners (on)"))
        self.a_sheet_round.setChecked(True)
        # ---- layers of the worksheet
        self.a_sheet_to_layer = A(tr("To &Layer"), lambda checked=False: self.move_selection_to_layer(),
                                  None, "layers", False,
                                  tr("Move the selection to the active layer; the arrow picks "
                                     "another one"))
        self.a_sheet_layers = A(tr("&Worksheet Layers"), self.open_layers_panel, None, None, False,
                                tr("Open the Layers panel: color, operation and settings per layer"))
        # ---- the photo of the laser bed under the worksheet (volura/bed_photo.py)
        self.a_bed_photo_load = A(tr("Load Bed Photo…"), lambda checked=False: self.load_bed_photo(),
                                  None, None, False,
                                  tr("Photograph the laser bed from above and show the photo "
                                     "straightened under the worksheet, to place a job on a "
                                     "leftover piece of material"))
        self.a_bed_photo_corners = A(tr("Set Bed Corners…"),
                                     lambda checked=False: self.bed_corners_dialog(), None, None,
                                     False,
                                     tr("Point out the four corners of the bed in the photo, "
                                        "once; the next photo from the same camera is "
                                        "straightened right away"))
        self.a_bed_photo_show = A(tr("Show Bed Photo"), self.toggle_bed_photo, None, None,
                                  checkable=True,
                                  tip=tr("Draw the photo of the bed under the grid and the paths "
                                         "of the worksheet"))
        self.a_bed_photo_show.setChecked(self.settings.bed_photo_show)
        self.a_bed_photo_remove = A(tr("Remove Bed Photo"), self.remove_bed_photo, None, None,
                                    False, tr("Take the photo of the bed off the worksheet"))
        # ---- sheet size and automatic nesting
        self.a_sheet_plaat = A(tr("&Sheet…"), lambda checked=False: self.open_sheet_settings(), None,
                               "sheet", False,
                               tr("Sheet size, material thickness, margin, gap and number of sheets"))
        self.a_sheet_nest = A(tr("Auto Arra&nge…"), lambda checked=False: self.auto_arrange(),
                              None, "nest", False,
                              tr("Arrange the parts over the sheets as economically as possible"))
        # ---- box with finger joints
        self.a_box_joint = A(tr("Box with &Finger Joints…"),
                             lambda checked=False: self.box_joint_dialog(), None, "boxjoint",
                             False,
                             tr("Box with finger joints for the laser cutter, on the worksheet "
                                "or as a preview in 3D"))
        self.a_lantern = A(tr("Lantern…"),
                           lambda checked=False: self.lantern_dialog(), None, "lantern",
                           False,
                           tr("Lantern for a tealight or an LED candle: a box of patterned "
                              "walls that throws light, from one sheet"))
        self.a_napkin = A(tr("Napkin Holder…"),
                          lambda checked=False: self.napkin_dialog(), None, "card_holder",
                          False,
                          tr("Napkin holder for the laser: a flat stack of napkins between "
                             "two patterned sides, with a weighted arm that lies on top of "
                             "them, from one sheet"))
        self.a_tissuebox = A(tr("Tissue Box Cover…"),
                             lambda checked=False: self.tissuebox_dialog(), None,
                             "card_holder", False,
                             tr("Tissue box cover for the laser: a finger-jointed sleeve that "
                                "slides down over a box of tissues, with a slot in the top "
                                "for the tissue and a pattern of openings in the walls"))
        self.a_birdhouse = A(tr("Birdhouse…"),
                             lambda checked=False: self.birdhouse_dialog(), None, "boxjoint",
                             False,
                             tr("Birdhouse for the garden: the flat parts of a nesting box for "
                                "the laser or the mill, with the entrance hole sized for the "
                                "bird you choose"))
        self.a_bird_feeder = A(tr("Bird Feeder…"),
                               lambda checked=False: self.bird_feeder_dialog(), None,
                               "boxjoint", False,
                               tr("Bird feeder for the garden: the flat parts of a seed feeder "
                                  "with a hopper and perches, on the worksheet or in the model"))
        self.a_bat_box = A(tr("Bat Box…"),
                           lambda checked=False: self.bat_box_dialog(), None,
                           "boxjoint", False,
                           tr("Bat box: a tall crevice box open at the bottom, with a landing "
                              "board, grooves for the bats to grip and a sloping roof - on the "
                              "worksheet or in the model"))
        self.a_cabinet = A(tr("Cabinet…"),
                           lambda checked=False: self.cabinet_dialog(), None, None,
                           False,
                           tr("Cabinet from sheet material, glued and screwed, with its cut "
                              "list, on the worksheet or as a preview in 3D"))
        self.a_speaker = A(tr("&Speaker Cabinet…"),
                           lambda checked=False: self.speaker_cabinet_dialog(), None, "speaker",
                           False,
                           tr("Loudspeaker cabinet from the Thiele-Small data of a driver, "
                              "on the worksheet or as a preview in 3D"))
        # ---- living hinge
        self.a_hinge = A(tr("&Living Hinge…"),
                         lambda checked=False: self.living_hinge_dialog(), None, "hinge", False,
                         tr("Fill a rectangle on the worksheet with the slits of a living "
                            "hinge, so the panel bends there"))
        # ---- vent pattern
        self.a_vent_pattern = A(tr("Vent Pattern…"),
                                lambda checked=False: self.vent_pattern_dialog(), None, "vent",
                                False,
                                tr("Fill the selected closed contour on the worksheet with a "
                                   "pattern of holes, for a ventilation grille or a speaker "
                                   "cover"))
        # ---- fit test
        self.a_fit_test = A(tr("Fit Test…"),
                            lambda checked=False: self.fit_test_dialog(), None, "fit_test", False,
                             tr("A comb of slots that shows which offset gives a good press "
                                "fit for the sheet you are cutting"))
        # ---- christmas ornaments
        self.a_ornament = A(tr("Christmas Ornament…"),
                            lambda checked=False: self.ornament_dialog(), None, "ornament",
                            False,
                            tr("Flat ornaments for the tree, cut from plywood or acrylic: a "
                               "star, a bauble, a snowflake, a tree, a bell or a heart with a "
                               "hole for the ribbon, a name or a year engraved in it and an "
                               "optional pattern of cut-outs, as one ornament or a sheet of "
                               "them"))
        # ---- mobiles
        self.a_mobile = A(tr("Mobile…"),
                          lambda checked=False: self.mobile_dialog(), None, "ornament",
                          False,
                          tr("A hanging mobile for the laser: stars, hearts, moons, clouds, "
                             "birds, fish or circles hanging from balanced arms in a tree, "
                             "every arm's hole worked out so the mobile hangs level, all the "
                             "parts cut from one sheet"))
        # ---- bookends
        self.a_bookends = A(tr("Bookends…"),
                            lambda checked=False: self.bookend_dialog(), None,
                            "text", False,
                            tr("A pair of bookends for the laser or the mill: an upright - a "
                               "plain panel, a word or the shape you selected - that stands on "
                               "a foot on two tabs, with a brace at the back of the upright, "
                               "cut flat from one sheet"))
        # ---- abacuses
        self.a_abacus = A(tr("Abacus…"),
                          lambda checked=False: self.abacus_dialog(), None,
                          "text", False,
                          tr("A counting frame for the laser or the mill: two end posts "
                             "that stand on their feet and carry the rails in through "
                             "slots, the top rail, the bottom rail and the reckoning bar "
                             "of a soroban or a suanpan with a hole for every rod, and "
                             "beads cut from the sheet as stacks of rings that slide on "
                             "the rods"))
        # ---- key racks
        self.a_key_rack = A(tr("Key Rack…"),
                            lambda checked=False: self.key_rack_dialog(), None,
                            "text", False,
                            tr("A key rack for the wall for the laser or the mill: a back "
                               "board with a name or house number engraved, a row of flat "
                               "hooks on tabs through slots, an optional shelf for letters "
                               "on two brackets and two keyhole hangers, cut flat from one "
                               "sheet"))
        # ---- name trains
        self.a_name_train = A(tr("Name Train…"),
                              lambda checked=False: self.name_train_dialog(), None,
                              "text", False,
                              tr("A toy train of a name for the laser or the mill: a locomotive "
                                 "and one wagon per letter, every wagon a base with the letter "
                                 "standing in it on two tabs, two side plates and four wheels "
                                 "on 4 mm dowels, with a hook at the back and an eye at the "
                                 "front so a twist tie links the wagons, all cut flat from one "
                                 "sheet"))
        # ---- marble runs
        self.a_marble_run = A(tr("Marble Run…"),
                              lambda checked=False: self.marble_run_dialog(), None,
                              "marble_run", False,
                              tr("A marble run for the wall for the laser or the mill: a back "
                                 "board with two keyhole hangers, a zigzag of ramps that stand "
                                 "out of it on tabs through slots, each with a guard strip and "
                                 "an end wall, a funnel to drop the marbles in and a catch cup "
                                 "under the last ramp, cut flat from one sheet"))
        # ---- trebuchets
        self.a_trebuchet = A(tr("Trebuchet…"),
                             lambda checked=False: self.trebuchet_dialog(), None,
                             "text", False,
                             tr("A desk trebuchet for the laser or the mill: two side rails "
                                "with three crossbars for the base, two A-frames standing on "
                                "tabs through notches in the rails, a long arm turning on a "
                                "dowel axle between them, a counterweight box hanging on a "
                                "second dowel that swings freely below the arm, washers that "
                                "keep the arm centred and a release pin at the long end, all "
                                "cut flat from one sheet"))
        # ---- sundials
        self.a_sundial = A(tr("Sundial…"),
                           lambda checked=False: self.sundial_dialog(), None,
                           "text", False,
                           tr("A horizontal garden sundial for the laser or the mill: a "
                              "round or square dial plate with the hour lines engraved "
                              "for the latitude, the hour numbers and the latitude mark "
                              "engraved, and a triangular gnomon that slots upright into "
                              "the plate at the latitude angle, cut flat from one sheet"))
        self.a_insect_hotel = A(tr("Insect Hotel…"),
                                lambda checked=False: self.insect_hotel_dialog(), None,
                                "boxjoint", False,
                                tr("Insect hotel for the garden: a house-shaped frame with "
                                   "compartments, a bar grille and drilled-hole bee blocks, on "
                                   "the worksheet or in the model"))
        # ---- toy cars
        self.a_toy_car = A(tr("Toy Car…"),
                           lambda checked=False: self.toy_car_dialog(), None,
                           "text", False,
                           tr("A little toy car or truck for the laser or the mill: the profile "
                              "of a car, a pickup, a bus or a truck cut as many times as the "
                              "layers you ask for and glued as a stack, with the windows in the "
                              "outer two layers, four wheels on two dowels and four washers "
                              "that keep them off the body"))
        # ---- jigsaw puzzle
        self.a_jigsaw = A(tr("Jigsaw Puzzle…"),
                          lambda checked=False: self.jigsaw_dialog(), None, "jigsaw", False,
                          tr("The cut lines of a jigsaw puzzle with knob-and-socket edges, over "
                             "a rectangle or over a selected shape, for a photo engraved on "
                             "plywood"))
        # ---- wooden puzzle
        self.a_puzzle = A(tr("Puzzle…"),
                          lambda checked=False: self.puzzle_dialog(), None, None, False,
                          tr("A wooden puzzle for the laser: a tangram of the seven classic "
                             "pieces from a square, the twelve pentominoes or the letters of a "
                             "name as solid pieces, each with a tray and a base to stand in"))
        # ---- polygon box
        self.a_polygon_box = A(tr("Polygon Box…"),
                               lambda checked=False: self.polygon_box_dialog(), None, None,
                               False,
                               tr("A box of five to twelve sides from one sheet: an N-gon "
                                  "bottom and lid and the walls as one strip that bends at "
                                  "every corner on a living hinge"))
        # ---- folding box or card
        self.a_fold_box = A(tr("Folding Box or Card…"),
                            lambda checked=False: self.fold_box_dialog(), None, "boxjoint",
                            False,
                            tr("The flat layout of a folding cardboard box or of a folded "
                               "card: the outline on the cut layer and the folds on a layer "
                               "of their own that the laser burns lightly, or as a "
                               "perforation of dashes for thick card"))
        # ---- slice the model into layers of one sheet
        self.a_slice_stack = A(tr("Slice Model into Layers…"),
                               lambda checked=False: self.slice_stack_dialog(), None, "layers",
                               False,
                               tr("The 3D model cut into flat layers of one sheet thickness: "
                                  "every layer an outline to cut, numbered, with alignment "
                                  "holes, so the layers glue up into the shape again"))
        # ---- a bowl as a stack of rings of one sheet
        self.a_ring_bowl = A(tr("Ring Bowl…"),
                             lambda checked=False: self.ring_bowl_dialog(), None, "ring_bowl",
                             False,
                             tr("A bowl cut as a stack of rings of one sheet thickness: every "
                                "ring an outline to cut, numbered, with a registration tick, "
                                "the rings nested in each other on the sheet to save material, "
                                "glued on top of each other and sanded smooth"))
        # ---- topographic map
        self.a_topo_map = A(tr("Topographic Map…"),
                            lambda checked=False: self.topo_map_dialog(), None, "topo_map",
                            False,
                            tr("A greyscale height map or an ESRI ASCII grid as a stack of "
                               "contour layers for the laser: one sheet per height level, "
                               "numbered, with registration holes so the layers glue up in "
                               "order"))
        # ---- interlocking slices
        self.a_sliceform = A(tr("Interlocking Slices…"),
                             lambda checked=False: self.sliceform_dialog(), None, "sliceform",
                             False,
                             tr("The selected 3D parts as two sets of flat slices that slot "
                                "into each other at right angles - one set along X, one along "
                                "Y - cut from sheet of a thickness you choose and laid out on "
                                "the worksheet, so the shape can be rebuilt without glue"))
        # ---- drawer dividers
        self.a_drawer_dividers = A(tr("Drawer Dividers…"),
                                   lambda checked=False: self.drawer_dividers_dialog(), None,
                                   "egg_crate", False,
                                   tr("An egg-crate insert for a drawer or a box, cut on the "
                                      "laser: strips of sheet that slide into each other with "
                                      "cross-halving joints, the compartments you choose and a "
                                      "frame around them if you want one"))
        # ---- wine rack
        self.a_wine_rack = A(tr("Wine Rack…"),
                             lambda checked=False: self.wine_rack_dialog(), None, None, False,
                             tr("A rack for bottles that lie down, neck out: every row a front "
                                "board with neck holes and a back board with body holes, held "
                                "apart by two side panels with finger joints, stacked in rows "
                                "for a cupboard shelf or for the wall"))
        # ---- spice rack
        self.a_spice_rack = A(tr("Spice Rack…"),
                              lambda checked=False: self.spice_rack_dialog(), None, None, False,
                              tr("A rack for spice jars that stand up: shelves for the jars of "
                                 "the size you have, a rail in front of every shelf so they "
                                 "cannot fall off, straight or stepped, standing on the counter "
                                 "or hung on the wall"))
        # ---- dollhouse furniture
        self.a_doll_furniture = A(tr("Dollhouse Furniture…"),
                                  lambda checked=False: self.doll_furniture_dialog(), None, None,
                                  False,
                                  tr("A table, a chair, a bed or a cupboard for the dollhouse, "
                                     "cut from sheet at the scale of the dollhouse and slotted "
                                     "together with tabs - no glue"))
        # ---- dice tower
        self.a_dice_tower = A(tr("Dice Tower…"),
                              lambda checked=False: self.dice_tower_dialog(), None, None, False,
                              tr("A tower that tumbles dice down to a tray: two side panels hold "
                                 "the baffles with finger joints, every baffle slopes down to the "
                                 "other side so the dice change side at every plate, and a tray "
                                 "in front of the exit catches them"))
        # ---- automaton
        self.a_automaton = A(tr("Automaton…"),
                             lambda checked=False: self.automaton_dialog(), None, None, False,
                             tr("A crank-driven automaton box for the laser: an open frame with a "
                                "crankshaft carrying cams of the kind you choose, followers that "
                                "ride on the cams and push rods up through the top, and a crank "
                                "handle - the base for a moving figure on top, all cut flat from "
                                "one sheet"))
        # ---- truss bridge
        self.a_truss_bridge = A(tr("Truss Bridge…"),
                                lambda checked=False: self.truss_bridge_dialog(), None, None,
                                False,
                                tr("A bridge to build and load-test: two side frames with the "
                                   "bars of a Warren, Pratt or Howe truss and its triangles as "
                                   "openings, cross beams that slide into slots of the chords "
                                   "and a deck, all cut from one sheet"))
        # ---- xylophone
        self.a_xylophone = A(tr("Xylophone…"),
                             lambda checked=False: self.xylophone_dialog(), None, None, False,
                             tr("A xylophone for the laser: bars from the note you pick up "
                                "over a major, pentatonic or chromatic scale, cut from one "
                                "sheet, hung on two rails and tuned by sanding their ends"))
        # ---- game board
        self.a_game_board = A(tr("Game Board…"),
                              lambda checked=False: self.game_board_dialog(), None,
                              "game_board", False,
                              tr("A chess, draughts or backgammon board for the laser: the "
                                 "outline to cut, the dark squares and the points to engrave, "
                                 "the coordinates in the border and the pieces to cut from the "
                                 "same sheet"))
        # ---- chess pieces
        self.a_chess_pieces = A(tr("Chess Pieces…"),
                                lambda checked=False: self.chess_pieces_dialog(), None,
                                "chess_pieces", False,
                                tr("A set of standing chess pieces for the laser: every piece "
                                   "two halves of sheet crossed at right angles, so it stands "
                                   "on two legs, the dark side with a band across its foot, "
                                   "cut from the same sheet as the board"))
        # ---- clock face
        self.a_clock_face = A(tr("Clock Face…"),
                              lambda checked=False: self.clock_face_dialog(), None,
                              "clock_face", False,
                              tr("A clock face for a quartz clock movement: the outline, the "
                                 "hour and minute marks, the numerals, the centre hole for the "
                                 "spindle and a keyhole hanger, cut and engraved on the "
                                 "worksheet"))
        # ---- perpetual calendar
        self.a_perpetual_calendar = A(tr("Perpetual Calendar…"),
                                      lambda checked=False: self.perpetual_calendar_dialog(),
                                      None, "clock_face", False,
                                      tr("A perpetual calendar of turning discs for the laser: a "
                                         "plate with three windows for the day, the date and the "
                                         "month, three discs that turn on pins behind it, a "
                                         "spacer that holds them and a back plate to hang it on"))
        # ---- advent calendar
        self.a_advent_calendar = A(tr("Advent Calendar…"),
                                   lambda checked=False: self.advent_calendar_dialog(),
                                   None, "clock_face", False,
                                   tr("A flat layered advent calendar for the laser: a front "
                                      "plate with 24 numbered doors on a living hinge, a spacer "
                                      "with a pocket behind every door and a back plate to hang "
                                      "it on"))
        # ---- kumiko pattern
        self.a_kumiko = A(tr("Kumiko Pattern…"),
                          lambda checked=False: self.kumiko_dialog(), None,
                          "kumiko", False,
                          tr("A Japanese lattice panel for the laser: asanoha (hemp leaf), goma "
                             "(sesame) or kikko (tortoise shell) laths in a frame, with the "
                             "openings between the laths cut out of one sheet - or only their "
                             "centre lines engraved"))
        # ---- celtic knot
        self.a_celtic = A(tr("Celtic Knot…"),
                          lambda checked=False: self.celtic_dialog(), None,
                          "celtic", False,
                          tr("Interlaced knot borders and panels with over-under crossings, for "
                             "engraving or cutting"))
        # ---- maze
        self.a_maze = A(tr("Maze…"),
                        lambda checked=False: self.maze_dialog(), None,
                        "maze", False,
                        tr("A maze on a grid of cells or on a disc of rings, with an entrance "
                           "and an exit: the walls cut out of one sheet with the corridors open "
                           "between them, or engraved - and the way out of it on a layer of its "
                           "own"))
        # ---- material test
        self.a_material_test = A(tr("Material Test…"),
                                 lambda checked=False: self.material_test_dialog(), None,
                                 "material_test", False,
                                 tr("A grid of squares, every one burned with its own power and "
                                    "speed, to find out what a material takes"))
        # ---- spirograph pattern
        self.a_spiro = A(tr("Spirograph Pattern…"),
                         lambda checked=False: self.spiro_dialog(), None,
                         "spiro", False,
                         tr("A rosette from a wheel rolling inside a ring or around it, or a "
                            "guilloché of wavy rings, engraved on the worksheet"))
        # ---- names from a list
        self.a_name_list = A(tr("Names from a List…"),
                             lambda checked=False: self.name_list_dialog(), None, "text", False,
                             tr("Paste a list of names and get one tag per name on the "
                                "worksheet - place cards, name tags, key rings, drawer labels - "
                                "with the name fitted inside a rounded rectangle, an ellipse or "
                                "a selected shape and the tags laid out in a grid over the sheet"))
        # ---- layered sign
        self.a_layered_sign = A(tr("Layered Sign…"),
                                lambda checked=False: self.layered_sign_dialog(), None,
                                "text", False,
                                tr("A sign of 2 to 5 stacked plates for the laser: the top plate "
                                   "the letters, every plate under it the outline of the plate "
                                   "above grown by a step - a halo in another colour - and a "
                                   "backing around everything, with alignment holes so the "
                                   "plates glue up in register"))
        # ---- picture frame
        self.a_picture_frame = A(tr("Picture Frame…"),
                                 lambda checked=False: self.picture_frame_dialog(), None,
                                 "text", False,
                                 tr("A layered picture frame for the laser: the front with the "
                                    "window for the photo, a passe-partout, a spacer with a "
                                    "pocket the photo slides into from the top and a back with "
                                    "a keyhole and a fold-out stand, all from the same sheet and "
                                    "glued up as a stack"))
        # ---- pinhole camera
        self.a_pinhole_camera = A(tr("Pinhole Camera…"),
                                  lambda checked=False: self.pinhole_camera_dialog(), None,
                                  "text", False,
                                  tr("A pinhole camera for the laser: a light-tight box for a "
                                     "sheet of photo paper, with a pinhole plate over an "
                                     "opening in the front, a shutter that slides on rails "
                                     "outside it and a back plate that holds the paper at the "
                                     "focal depth, with a table of exposure times"))
        # ---- periscope
        self.a_periscope = A(tr("Periscope…"),
                             lambda checked=False: self.periscope_dialog(), None,
                             "text", False,
                             tr("A periscope for the laser: a tall tube with a window "
                                "near the top at the front and near the bottom at the "
                                "back, two mirrors at 45° inside that carry the view "
                                "over a wall, and the mirror holders cut from the same "
                                "sheet"))
        # ---- shadow box
        self.a_shadow_box = A(tr("Shadow Box…"),
                              lambda checked=False: self.shadow_box_dialog(), None,
                              "text", False,
                              tr("A layered shadow box for the laser: a scene in depth on 3 to 8 "
                                 "scene plates that get lower and more detailed towards the "
                                 "front, stacked with spacer frames inside a frame with a window "
                                 "and a back with a keyhole and a slot for the cable of an LED "
                                 "strip, all from one sheet"))
        # ---- bearing block
        self.a_bearing_block = A(tr("Bearing Block…"),
                                 lambda checked=False: self.bearing_block_dialog(), None,
                                 "bearing_block", False,
                                 tr("Add a housing for one ball bearing: a pocket the outside of "
                                    "the bearing is pressed into, a lip the axle stands on and a "
                                    "shaft hole through it; a pillow block stands on a base with "
                                    "two bolts through it, a flange is bolted from above with four "
                                    "or with two holes, and it prints on its back with the pocket "
                                    "open upwards"))
        # ---- spur gear
        self.a_spur_gear = A(tr("Spur Gear…"),
                             lambda checked=False: self.spur_gear_dialog(), None, "gear", False,
                             tr("Add an involute spur gear to the worksheet, with the teeth, "
                                "the module and the bore you choose"))
        self.a_spur_gear_3d = A(tr("Spur Gear…"),
                                lambda checked=False: self.spur_gear_dialog(solid=True), None,
                                None, False,
                                tr("Add a printable involute spur gear to the model, with "
                                   "the teeth, the module, the bore and the thickness you "
                                   "choose"))
        # ---- project box
        self.a_project_box = A(tr("Project Box…"),
                               lambda checked=False: self.project_box_dialog(), None, None,
                               False,
                               tr("Add a printed enclosure to the model: a box with the "
                                  "inside size you choose and a lid that slides into it"))
        # ---- knob
        self.a_knob = A(tr("Knob…"),
                        lambda checked=False: self.knob_dialog(), None, None, False,
                        tr("Add a printable thumb knob to the model, with the grip you choose "
                           "and a mount for a nut, a bolt head or a shaft"))
        # ---- standoff
        self.a_standoff = A(tr("Standoff…"),
                            lambda checked=False: self.standoff_dialog(), None, None, False,
                            tr("Add printable standoffs to the model: spacers for a PCB or a "
                               "panel, round or hexagonal, with a through hole, a self-tapping "
                               "pilot or a hole for a heat-set insert"))
        # ---- label plate
        self.a_label_plate = A(tr("Label Plate…"),
                               lambda checked=False: self.label_plate_dialog(), None, None,
                               False,
                               tr("Add a printable name tag or drawer label to the model: your "
                                  "text raised or engraved on a plate, with a hole to hang it up"))
        # ---- Braille label
        self.a_braille_label = A(tr("Braille Label…"),
                                 lambda checked=False: self.braille_label_dialog(), None,
                                 "braille_label", False,
                                 tr("Add a printable Braille label to the model: the text in "
                                    "raised dots in the sizes a fingertip reads, with the same "
                                    "text in letters above the dots and a hole to hang it up"))
        # ---- QR code tag
        self.a_qr_code_tag = A(tr("QR Code Tag…"),
                               lambda checked=False: self.qr_code_tag_dialog(), None,
                               "qr_code_tag", False,
                               tr("Add a printable tag with a QR code on it to the model: the size "
                                  "of the code is said in its squares, so a phone reads it from as "
                                  "far as you want; it stands raised in a second color on the plate "
                                  "or is engraved into it so it still reads after the paint, the "
                                  "error correction says how much of it may be damaged, and a "
                                  "caption tells in letters what the code links to"))
        # ---- cable clip
        self.a_cable_clip = A(tr("Cable Clip…"),
                              lambda checked=False: self.cable_clip_dialog(), None, None,
                              False,
                              tr("Add printable cable clips to the model: a ring that snaps "
                                 "round a cable and a foot to screw against a wall or under a "
                                 "desk"))
        # ---- print-in-place ball joint
        self.a_print_ball_joint = A(tr("Print-in-Place Ball Joint…"),
                                    lambda checked=False: self.ball_joint_dialog(), None,
                                    "print_ball_joint", False,
                                    tr("Add a printable ball joint to the model: a ball in its "
                                       "socket with a stem to turn, printed in one piece on a "
                                       "slender foot that you break off, with slits in the wall of "
                                       "the socket that hold the position"))
        # ---- print-in-place hinge
        self.a_print_hinge = A(tr("Print-in-Place Hinge…"),
                               lambda checked=False: self.hinge_dialog(), None, "print_hinge",
                               False,
                                tr("Add a printable hinge to the model: two leaves that lie flat "
                                   "on the bed, joined by a row of knuckles around a pin, so it "
                                   "prints as one piece and turns as soon as it comes off the "
                                   "printer"))
        # ---- hinge on two faces
        self.a_hinge_on_faces = A(tr("Hinge on Two Faces…"),
                                  lambda checked=False: self.hinge_on_faces_dialog(), None,
                                  "print_hinge", False,
                                  tr("Put a print-in-place hinge between two faces of two parts: "
                                     "select one face on each part, and the two hinge halves are "
                                     "fused into the parts, with the pin in one and the hole in "
                                     "the other"))
        # ---- snap-fit clip
        self.a_snap_fit = A(tr("Snap-Fit Clip…"),
                            lambda checked=False: self.snap_fit_dialog(), None, None, False,
                            tr("Add a printable snap-fit clip to the model: a hook with a "
                               "barbed beam that springs through the window of its catch and "
                               "holds, printed lying on its side so the beam bends inside its "
                               "own layers, with the strain of the click checked against the "
                               "material"))
        # ---- battery holder
        self.a_battery_holder = A(tr("Battery Holder…"),
                                  lambda checked=False: self.battery_holder_dialog(), None,
                                  "battery_holder", False,
                                  tr("Add a printable battery holder to the model: a block with "
                                     "an open cradle per cell, so the cells press in from above, "
                                     "the wires come through the slots in the end walls and flat "
                                     "head screws mount the holder through the floor"))
        # ---- storage bin
        self.a_storage_bin = A(tr("Storage Bin…"),
                               lambda checked=False: self.storage_bin_dialog(), None,
                               "storage_bin", False,
                               tr("Add a printable storage bin to the model: an open-top box "
                                  "whose compartments are made by straight dividers, open at "
                                  "the front so you reach in when bins stand on each other, "
                                  "with a slot in the front for a label"))
        # ---- bin wall rack
        self.a_bin_rack = A(tr("Bin Wall Rack…"),
                            lambda checked=False: self.bin_rack_dialog(), None,
                            "bin_rack", False,
                            tr("Add a printable wall rack to the model: a plate with a grid of "
                               "rails that storage bins with a wall hook hang on, and "
                               "countersunk holes to screw it to the wall"))
        # ---- cable chain
        self.a_cable_chain = A(tr("Cable Chain…"),
                               lambda checked=False: self.cable_chain_dialog(), None,
                               "cable_chain", False,
                               tr("Add a printable cable chain to the model: links that are "
                                  "printed in one piece, already in each other, and turn on "
                                  "their pins"))
        # ---- gridfinity
        self.a_gridfinity = A(tr("Gridfinity…"), lambda checked=False: self.gridfinity_dialog(),
                              None, "gridfinity", False,
                              tr("Add a Gridfinity bin or baseplate to the model: the open "
                                 "storage grid of 42 mm, whose bins stand on any Gridfinity "
                                 "baseplate and on each other"))
        # ---- tool insert
        self.a_tool_insert = A(tr("Tool Insert…"),
                               lambda checked=False: self.tool_insert_dialog(), None,
                               "tool_insert", False,
                               tr("Add a bin or a drawer insert with a pocket shaped like every "
                                  "tool: a closed outline of the worksheet or of a drawing, traced "
                                  "as it is drawn, becomes a pocket the tool drops into, with a "
                                  "notch beside it so you can lift it out; it prints with the "
                                  "pockets open upwards, without support"))
        # ---- pegboard
        self.a_pegboard = A(tr("Pegboard…"), lambda checked=False: self.pegboard_dialog(),
                            None, "pegboard", False,
                            tr("Add a pegboard of 1/4 inch holes at 1 inch, or a hook, a shelf or "
                               "a tool holder that hangs on it on two pegs and prints on its "
                               "side"))
        # ---- hose adapter
        self.a_hose_adapter = A(tr("Hose Adapter…"),
                                lambda checked=False: self.hose_adapter_dialog(), None, "hose",
                                False,
                                tr("Add a reducer between two hoses, with barbs or plain ends "
                                   "and a collar between them: it prints upright without "
                                   "support"))
        # ---- funnel adapter
        self.a_funnel_adapter = A(tr("Funnel / Adapter…"),
                                  lambda checked=False: self.funnel_adapter_dialog(), None,
                                  "funnel", False,
                                  tr("Add a hollow funnel or adapter between a round, rectangular "
                                     "or drawn outline at the bottom and one at the top, with the "
                                     "wall, offset, twist and spigots you choose"))
        # ---- hose clamp
        self.a_hose_clamp = A(tr("Hose Clamp…"),
                              lambda checked=False: self.hose_clamp_dialog(), None,
                              "hose_clamp", False,
                              tr("Add a printable hose clamp to the model: a ratchet band that "
                                 "closes round a hose or a pipe of the diameter you enter and "
                                 "keeps its grip over the range you choose"))
        # ---- fan guard
        self.a_fan_guard = A(tr("Fan Guard…"), lambda checked=False: self.fan_guard_dialog(),
                             None, "fan", False,
                             tr("Add a guard for a square fan of 40 to 140 mm: a plate with the "
                                "screw holes of the fan and a grille of rings, spokes or a grid "
                                "over the blades"))
        # ---- desk grommet
        self.a_grommet = A(tr("Desk Grommet…"), lambda checked=False: self.grommet_dialog(),
                           None, "grommet", False,
                           tr("Add a cable pass-through for a hole in a desk top: a flange that "
                              "lies on the desk, a ribbed sleeve in the hole and a lid with a "
                              "slot for the cables"))
        # ---- corner bracket
        self.a_bracket = A(tr("Corner Bracket…"), lambda checked=False: self.bracket_dialog(),
                           None, "bracket", False,
                           tr("Add an L-shaped angle bracket with screw holes in both legs: it "
                              "prints on its side, so the layer lines run round the bend, and "
                              "gussets and a rounded inner corner make that bend strong"))
        # ---- zip-tie mount
        self.a_tie_mount = A(tr("Zip-Tie Mount…"),
                             lambda checked=False: self.tie_mount_dialog(), None, "tie_mount",
                             False,
                             tr("Add a cable-tie anchor with one screw through its base: the tie "
                                "slides through a tunnel in the bridge over it, and the head of "
                                "the screw ends in the floor of that tunnel"))
        # ---- bit holder
        self.a_bit_holder = A(tr("Bit Holder…"),
                              lambda checked=False: self.bit_holder_dialog(), None, "bit_holder",
                              False,
                              tr("Add a block that stands 1/4 inch screwdriver bits upright in "
                                 "rows: the hexagonal sockets hold them by the flats, the rows "
                                 "lean towards you and the front has a ledge for a label"))
        # ---- memory card holder
        self.a_card_holder = A(tr("Memory Card Holder…"),
                               lambda checked=False: self.card_holder_dialog(), None,
                               "card_holder", False,
                               tr("Add a block that stands SD cards, microSD cards and USB sticks "
                                  "upright in slots of their own size: the slots are open at the "
                                  "top and the front of a column dips down, so you can pinch the "
                                  "card out"))
        # ---- wall hook
        self.a_wall_hook = A(tr("Wall Hook…"),
                             lambda checked=False: self.wall_hook_dialog(), None, "wall_hook",
                             False,
                             tr("Add a J-shaped hook that you screw to a wall: the plate lies "
                                "against it, the arm reaches out and the tip stops what hangs on "
                                "it from sliding off; it prints on its side, so the layer lines "
                                "run along the hook"))
        # ---- wind meter
        self.a_wind_meter = A(tr("Wind Meter…"),
                              lambda checked=False: self.wind_meter_dialog(), None, "wind_meter",
                              False,
                              tr("Add a cup anemometer that turns on a 608 skate bearing: half-sphere "
                                 "cups on arms around a hub, and a magnet in the hub that a reed "
                                 "switch or a hall sensor below counts once a turn; the post stands "
                                 "in a broom stick"))
        # ---- french cleat
        self.a_french_cleat = A(tr("French Cleat…"),
                                lambda checked=False: self.french_cleat_dialog(), None,
                                "french_cleat", False,
                                tr("Add a wall rail with a 45 degree top and a holder that hangs "
                                   "on it without a screw of its own: the rail is screwed to the "
                                   "wall, the holder carries the same outline turned over and "
                                   "hooks over the rail, and lifting it takes it off again; choose "
                                   "a rail, a hook, a rod for a spool or a bin"))
        # ---- phone stand
        self.a_phone_stand = A(tr("Phone Stand…"),
                               lambda checked=False: self.phone_stand_dialog(), None,
                               "phone_stand", False,
                               tr("Add a stand a phone or a tablet leans in: the back support "
                                  "holds it at the angle you choose and the lip keeps its foot in "
                                  "the slot; the base is as long as the lean needs and a gap in "
                                  "the middle lets a charging cable through"))
        # ---- spool adapter
        self.a_spool_adapter = A(tr("Spool Adapter…"),
                                 lambda checked=False: self.spool_adapter_dialog(), None,
                                 "spool_adapter", False,
                                 tr("Add a hub that fills the hole of a filament spool, so it "
                                    "turns true on a thin rod or the 608 bearing of a spool "
                                    "holder; it stands on a flange that keeps it from sliding in "
                                    "and spokes hold it together where there is plastic to save"))
        # ---- spring
        self.a_spring = A(tr("Spring…"),
                          lambda checked=False: self.spring_dialog(), None, "spring", False,
                          tr("Add a printable spring to the model: a zigzag strip folded on the "
                             "bed that gives when it is compressed, or a spiral strip that gives "
                             "when its hub is turned; both are printed lying flat, with holes for "
                             "the screws that hold them and a stiffness estimate for the material"))
        # ---- timing pulley and belt idler
        self.a_timing_pulley = A(tr("Timing Pulley…"),
                                 lambda checked=False: self.pulley_dialog(), None,
                                 "timing_pulley", False,
                                 tr("Add a wheel that takes a toothed belt of GT2, GT3 or HTD 3M, "
                                    "or the smooth wheel such a belt runs over: the belt and the "
                                    "number of teeth say its diameter, the collars keep the belt on "
                                    "it and a hub carries the bore, a flat for the shaft and an M3 "
                                    "set screw whose nut is captured in a slot that needs no "
                                    "support; it prints on its collar with nothing hanging over"))
        # ---- drawer organizer
        self.a_drawer_organizer = A(tr("Drawer Organizer…"),
                                    lambda checked=False: self.drawer_organizer_dialog(), None,
                                    "drawer_organizer", False,
                                    tr("Add a tray that drops into a drawer and divides it into "
                                       "compartments; it is made a little smaller than the drawer "
                                       "so it drops in, its compartments have rounded corners you "
                                       "scoop out and its inner walls have a finger notch to lift "
                                       "an item out"))
        # ---- plant pot
        self.a_plant_pot = A(tr("Plant Pot…"),
                             lambda checked=False: self.plant_pot_dialog(), None, "plant_pot",
                             False,
                             tr("Add a flower pot that prints without support: its wall leans "
                                "outwards, its floor has drain holes and channels under it lead "
                                "the water out; the saucer that catches that water prints beside "
                                "it"))
        # ---- cable winder
        self.a_cable_winder = A(tr("Cable Winder…"),
                                lambda checked=False: self.cable_winder_dialog(), None,
                                "cable_winder", False,
                                tr("Add an H-shaped plate to wind a cable round: a slot is cut "
                                   "from each end so the cable winds on the middle part, the ends "
                                   "keep it in, a keyhole clamps its end and it prints lying flat "
                                   "without support"))
        # ---- lamp shade
        self.a_lamp_shade = A(tr("Lamp Shade…"),
                              lambda checked=False: self.lamp_shade_dialog(), None, "lamp_shade",
                              False,
                              tr("Add a lamp shade and the ring its bulb holder hangs in: the "
                                 "shape is a preset or drawn with your own points, ribs, a twist, "
                                 "facets or waves stand out of its wall, the shade prints in vase "
                                 "mode on its widest end and the hole of the ring is cut for an "
                                 "E27 or an E14 holder"))
        # ---- lithophane
        self.a_lithophane = A(tr("Lithophane…"),
                              lambda checked=False: self.lithophane_dialog(), None, "lithophane",
                              False,
                              tr("Add a plate whose thickness is the brightness of a photo: dark "
                                 "is thick and light is thin, so with a light behind the plate the "
                                 "photo appears; it prints standing up, which is how it gets its "
                                 "quality"))
        # ---- hex key holder
        self.a_hex_key_holder = A(tr("Hex Key Holder…"),
                                  lambda checked=False: self.hex_key_holder_dialog(), None,
                                  "hex_key_holder", False,
                                  tr("Add a block that holds a set of hex keys upright: every key "
                                     "stands the short leg down in a hexagonal hole of its own, the "
                                     "top steps down towards the small keys so they stick out as "
                                     "far as the long ones and the sizes engrave themselves in "
                                     "front of the holes"))
        # ---- screw-top jar
        self.a_screw_jar = A(tr("Screw-Top Jar…"),
                             lambda checked=False: self.screw_jar_dialog(), None, "screw_jar",
                             False,
                             tr("Add a round jar with a lid that screws on: the jar prints "
                                "standing on its floor and the lid on its top, both without "
                                "support, with play between the threads so the lid turns"))
        # ---- bag clip
        self.a_bag_clip = A(tr("Bag Clip…"),
                            lambda checked=False: self.bag_clip_dialog(), None, "bag_clip",
                            False,
                            tr("Add a flat spring clip that closes a bag: two arms with a gap "
                               "between them are joined by a loop that flexes, a hook snaps over "
                               "the upper arm and teeth bite into the bag; it prints lying flat "
                               "without support"))
        # ---- coaster
        self.a_coaster = A(tr("Coaster…"),
                           lambda checked=False: self.coaster_dialog(), None, "coaster",
                           False,
                           tr("Add a flat coaster with a rim that catches what runs down a glass: "
                              "round, hexagonal or square, with rings or a grid grooved into the "
                              "top for grip; it prints lying flat without support"))
        # ---- cookie cutter
        self.a_cookie_cutter = A(tr("Cookie Cutter…"),
                                 lambda checked=False: self.cookie_cutter_dialog(), None,
                                 "cookie_cutter", False,
                                 tr("Add a cutter you press through dough, fondant or clay, made of "
                                    "a closed outline of the worksheet, a drawing or a word: a thin "
                                    "wall that follows the outline, sharp on top to cut and standing "
                                    "on a wide flange you press on, so it prints lying flat without "
                                    "support"))
        # ---- filament clip
        self.a_filament_clip = A(tr("Filament Clip…"),
                                 lambda checked=False: self.filament_clip_dialog(), None,
                                 "filament_clip", False,
                                 tr("Add a clip that pushes onto the rim of a filament spool and "
                                    "holds the loose end of the thread: two jaws grip the flange "
                                    "and the filament snaps sideways into a hole that a narrower "
                                    "slit holds; it prints lying flat without support"))
        # ---- plant label
        self.a_plant_label = A(tr("Plant Label…"),
                               lambda checked=False: self.plant_label_dialog(), None,
                               "plant_label", False,
                               tr("Add a stake you push into the soil of a pot, with a flat head "
                                  "that carries the name of the plant in letters standing out of "
                                  "the plastic: the stake is 8 mm wide and pointed, so it is easy "
                                  "to push in, and the label prints lying flat without support"))
        # ---- desk hook
        self.a_desk_hook = A(tr("Desk Hook…"),
                             lambda checked=False: self.desk_hook_dialog(), None, "desk_hook",
                             False,
                             tr("Add a hook that slides over the edge of a desk top without a "
                                "single screw and hangs below it, for headphones or a bag: an arm "
                                "lies on the desk and a bump clamps under it while a U hangs down; "
                                "it prints lying on its side without support"))
        # ---- door wedge
        self.a_door_wedge = A(tr("Door Wedge…"),
                              lambda checked=False: self.door_wedge_dialog(), None, "door_wedge",
                              False,
                              tr("Add a wedge you push under a door to hold it open: thick at one "
                                 "end and thin at the other, with teeth on the slope that bite into "
                                 "the floor when the door tries to push it out and a hole through "
                                 "the thick end to hang it on a hook; it prints lying on its side "
                                 "without support"))
        # ---- soap dish
        self.a_soap_dish = A(tr("Soap Dish…"),
                             lambda checked=False: self.soap_dish_dialog(), None, "soap_dish",
                             False,
                             tr("Add a dish a bar of soap lies on: the soap does not lie in the "
                                "tray but on ribs, and every gap between two ribs has a slot "
                                "through the floor so the water runs off and the soap dries; it "
                                "prints flat on its floor without support"))
        # ---- pen cup
        self.a_pen_cup = A(tr("Pen Cup…"),
                           lambda checked=False: self.pen_cup_dialog(), None, "pen_cup",
                           False,
                           tr("Add a round cup that stands on your desk and holds pens: its wall "
                              "carries a band of diamond windows, and because the sides of every "
                              "diamond lean at 45 degrees the band prints open while the cup stands "
                              "on its own floor - nothing needs support"))
        # ---- kaleidoscope
        self.a_kaleidoscope = A(tr("Kaleidoscope…"),
                                lambda checked=False: self.kaleidoscope_dialog(), None,
                                "kaleidoscope", False,
                                tr("Add a tube that holds three mirror strips in a triangle: look "
                                   "through the peep hole at the eye end and turn the cell at the "
                                   "other end, where loose beads between two clear discs fall into "
                                   "the light and the mirrors turn them into ever new patterns; the "
                                   "tube, the cell and the ring print without support"))
        # ---- cable comb
        self.a_cable_comb = A(tr("Cable Comb…"),
                              lambda checked=False: self.cable_comb_dialog(), None, "cable_comb",
                              False,
                              tr("Add a flat comb that keeps a bundle of cables side by side: every "
                                 "cable clicks into its own round seat through an opening that is "
                                 "narrower than the cable, so the bundle stays in line behind your PC "
                                 "instead of tangling in one knot; it prints lying flat, so nothing "
                                 "needs support"))
        # ---- cable gland
        self.a_cable_gland = A(tr("Cable Gland…"),
                               lambda checked=False: self.cable_gland_dialog(), None,
                               "cable_gland", False,
                               tr("Add a gland that leads a cable through the wall of an enclosure: "
                                  "a body with two metric threads, a lock nut that holds it in the "
                                  "wall, a tube that is cut into fingers the dome cap closes round "
                                  "the cable, and the sleeve that goes between them - print that one "
                                  "in TPU; every part prints standing on a face of its own, with no "
                                  "support but in the threads"))
        # ---- planetary gearbox
        self.a_planetary_gearbox = A(tr("Planetary Gearbox…"),
                                     lambda checked=False: self.planetary_gearbox_dialog(), None,
                                     "planetary_gearbox", False,
                                     tr("Add a gear train of a sun, three planets and an internal "
                                        "ring: the planets share the load and the output turns on "
                                        "the same axis the input comes in on, so a big reduction "
                                        "fits in one round box; the wheels are searched from the "
                                        "ratio you ask - whole teeth that also stand between the "
                                        "spaces of the ring - and two stages multiply to reach what "
                                        "no single set can"))
        # ---- holding tabs
        self.a_holding_tabs = A(tr("Holding &Tabs…"),
                                lambda checked=False: self.holding_tabs_dialog(), None, "tabs",
                                False,
                                tr("Leave small uncut bridges in the selected closed contours, "
                                   "so a part stays in the sheet until the job is done"))
        # ---- split into tiles
        self.a_split_tiles = A(tr("Split into &Tiles…"),
                               lambda checked=False: self.split_tiles_dialog(), None, "tiles",
                               False,
                               tr("Cut the selected shapes that are larger than the bed into "
                                  "tiles that fit, with dovetail or puzzle joints along the "
                                  "seams so the sign goes back together and gets glued"))
        # ---- flat-pack joint
        self.a_flatpack = A(tr("Flat-&Pack Joint…"),
                            lambda checked=False: self.flatpack_dialog(), None, "flatpack",
                            False,
                            tr("A shelf into a side or a leg into a top: select the closed "
                               "outline of one panel and the two-point line on the other one, "
                               "where its middle will sit, and the tabs, the slots and the "
                               "wedges are cut"))
        # ---- stencil
        self.a_stencil = A(tr("Make Stencil…"),
                           lambda checked=False: self.stencil_dialog(), None, "stencil", False,
                           tr("Cut the selected shapes out of the sheet and hold the islands "
                              "they leave - the middle of an O, A, B or 8 - with bridges of "
                              "plate, so the stencil comes off the machine in one piece"))
        # ---- rubber stamp
        self.a_stamp = A(tr("Rubber Stamp…"),
                         lambda checked=False: self.stamp_dialog(), None, "stamp", False,
                         tr("Turn the selected closed shapes - a line of text, a logo - into a "
                            "rubber stamp: the letters mirrored and standing, the background "
                            "around them burnt away and a shoulder of rings around every letter "
                            "so its edge does not break off, with the outline of the stamp to cut"))
        # ---- edge-lit sign
        self.a_edge_lit = A(tr("Edge-Lit Sign…"),
                            lambda checked=False: self.edge_lit_dialog(), None, "edge_lit",
                            False,
                            tr("Turn the selected shapes into an edge-lit sign: the artwork "
                               "engraved in an acrylic panel and a base of flat sheet with a "
                               "channel for an LED strip"))
        # ---- print and cut
        self.a_printcut_marks = A(tr("Add Registration Marks…"),
                                  lambda checked=False: self.print_cut_marks_dialog(), None,
                                  None, False,
                                  tr("Put three registration marks around the selection, to "
                                     "print the artwork and cut its outline over it with the "
                                     "laser"))
        self.a_printcut_export = A(tr("Export for Printing…"),
                                   lambda checked=False: self.print_cut_export(), None,
                                   None, False,
                                   tr("Write the filled artwork and the registration marks as "
                                      "a PDF at their true size, for the printer"))
        self.a_printcut_align = A(tr("Align to the Marks…"),
                                  lambda checked=False: self.align_marks_dialog(), None,
                                  None, False,
                                  tr("Move the cut paths onto the printed marks, from the mark "
                                     "positions you measured on the machine"))
        # ---- round corners
        self.a_round_corners = A(tr("Round &Corners…"),
                                 lambda checked=False: self.round_corners_dialog(), None,
                                 "round_corners",
                                 False,
                                 tr("Round the sharp corners of the selected paths with a "
                                    "radius, so a cut panel has no sharp edges left"))
        # ---- dogbone corners
        self.a_dogbone_corners = A(tr("&Dogbone Corners…"),
                                   lambda checked=False: self.dogbone_corners_dialog(),
                                   None, "dogbone", False,
                                   tr("Cut a round relief in every inside corner of the "
                                      "selected closed contours, so a round mill leaves no "
                                      "fillet in the corner"))
        # ---- inlay work
        self.a_make_inlay = A(tr("Make &Inlay…"),
                              lambda checked=False: self.inlay_dialog(), None, "inlay", False,
                              tr("Let the selected shape into a board: a pocket in the base "
                                 "board and a plug that fits it, both made from one profile "
                                 "that a pocket and an outside contour can mill exactly"))
        self.a_make_inlay.setEnabled(False)

    def sheet_tool_act(self, label, name, tip=None):
        """Button for a 2D tool; the key works on the worksheet (M, Q, S, Space)."""
        a = self.act(label, lambda checked=False, n=name: self.sheet_view.set_tool(n), None,
                     name, checkable=True, tip=tip)
        self.sheet_tool_actions[name] = a
        key = SHEET_TOOL_KEYS.get(name)
        if tip and key:
            a.setProperty(TIP_BASE, "")   # not from the action's shortcuts: it has none
            a.setToolTip(f"{tip} ({key})")
        return a

    def _build_menus(self):
        """The menu bar. Every command that only works on the 3D model or only on the 2D
        worksheet is marked for its mode (`_menu_modes`), and `_show_mode_menus` shows just
        the commands of the mode you are in; what is not marked works in both."""
        mb = self.menuBar()
        self._menu_modes = {}
        T, S = self.tool_actions, self.sheet_tool_actions

        def only(mode, *items):
            for a in items:
                if a is not None:
                    act = a.menuAction() if isinstance(a, QMenu) else a
                    self._menu_modes[id(act)] = (act, mode)
            return items

        def sub(title, parent, items, mode=None):
            menu = QMenu(title, parent)
            self.fill(menu, items)
            if mode:
                only(mode, menu)
            return menu

        # ---- File
        m = mb.addMenu(tr("&File"))
        export = QMenu(tr("&Export"), m)
        self.fill(export, only("3d", self.a_exp_stl, self.a_exp_3mf, self.a_exp_colors,
                               self.a_exp_obj, self.a_exp_step, self.a_exp_mill3d) + (None,) +
                  only("2d", self.a_exp_svg2d, self.a_exp_dxf2d, self.a_exp_gcode,
                       self.a_exp_mill, self.a_exp_vinyl, self.a_exp_pen))
        self.recent_menu = QMenu(tr("&Recent Files"), m)
        self.update_recent_menu()
        self.fill(m, (self.a_new, self.a_open, self.recent_menu, None,
                      self.a_save, self.a_save_as, self.a_save_copy, None,
                      self.a_import)
                  + only("2d", self.a_import_picture, self.a_trace_photo)
                  + (export, None)
                  + only("3d", self.a_print, self.a_slice, self.a_slice_all, self.a_slice_resin)
                  + (None, self.a_quit))

        # ---- Edit
        m = mb.addMenu(tr("&Edit"))
        unhide = sub(tr("U&nhide"), m, (self.a_unhide_sel, self.a_unhide_last, self.a_unhide))
        unlock = sub(tr("Unl&ock"), m, (self.a_unlock_sel, self.a_unlock_all))
        self.fill(m, (self.a_undo, self.a_redo, None)
                  + only("3d", self.a_cut, self.a_copy, self.a_paste, self.a_paste_loc,
                         self.a_delete, self.a_erase_guides, None,
                         self.a_sel_all, self.a_sel_none, None,
                         self.a_hide, unhide, None,
                         self.a_lock, unlock, None,
                         self.a_component, self.a_group, self.a_close_group)
                  + only("2d", self.a_sheet_delete, None,
                         self.a_sheet_sel_all, self.a_sheet_sel_none))

        # ---- View
        m = mb.addMenu(tr("&View"))
        edge_style = sub(tr("&Edge Style"), m, (self.a_edges, self.a_back_edges))
        face_style = sub(tr("Face St&yle"), m,
                         (self.a_xray, self.a_overhangs, self.a_collisions, self.a_thin_walls,
                          self.a_tight_fits, None,
                          self.a_wireframe, self.a_hidden_lines, self.a_shaded,
                          self.a_monochrome))
        comp_edit = sub(tr("Co&mponent Edit"), m, (self.a_hide_rest,))
        bed_photo = sub(tr("Bed Photo"), m, (self.a_bed_photo_load, self.a_bed_photo_corners,
                                             self.a_bed_photo_show, self.a_bed_photo_remove))
        self.fill(m, (self.a_toolbars, self.a_sheet, None)
                  + only("3d", self.a_hidden_geometry, self.a_axes, self.a_guides, self.a_grid,
                         self.a_view_cube, self.a_section,
                         None, edge_style, face_style, comp_edit)
                  + only("2d", self.a_sheet_grid, self.a_sheet_layers, None, bed_photo))

        # ---- Camera
        m = mb.addMenu(tr("&Camera"))
        std_views = sub(tr("&Standard Views"), m,
                        tuple(self.views[k] for k in
                              ("top", "bottom", "front", "back", "left", "right", "iso")))
        self.fill(m, only("3d", self.a_prev_view, self.a_next_view, std_views, None,
                          self.a_ortho, self.a_persp, None,
                          T["orbit"], T["pan"], T["zoom"], self.a_fov, self.a_zoom_window)
                  + (self.a_extents,))

        # ---- Draw: lines and shapes, and the parts Volura builds for you
        m = mb.addMenu(tr("&Draw"))
        lines = sub(tr("&Lines"), m, (T["line"], self.a_freehand))
        arcs = sub(tr("&Arcs"), m, (self.a_arc, self.a_arc2, self.a_arc3, self.a_pie))
        shapes = sub(tr("&Shapes"), m, (T["rectangle"], self.a_rotrect, T["circle"],
                                        T["polygon"]))
        primitives = sub(tr("&Basic Shapes"), m, (self.a_box, self.a_cylinder, self.a_cone,
                                                   self.a_sphere, self.a_torus))
        categories = tuple(sub(tr(title), m, tuple(getattr(self, name) for name in names))
                           for title, names in PART_CATEGORIES)
        self.favourites_menu = QMenu(tr("&Favourites"), m)
        self.a_fav_add = self.act(tr("Add Last Part to Favourites…"), self.add_part_favourite)
        self.a_fav_manage = self.act(tr("Manage Favourites…"), self.manage_part_favourites)
        self.a_fav_none = self.act(tr("No favourites yet"), lambda checked=False: None)
        self.a_fav_none.setEnabled(False)
        self.update_favourites_menu()
        parts_menu = sub(tr("&Parts"), m, (self.favourites_menu,) + categories)
        self.parts_menu = parts_menu
        self._parts_categories = {clean_text(title): menu
                                  for (title, _), menu in zip(PART_CATEGORIES, categories)}
        for menu in categories:
            for a in self.flat_actions(menu):
                # the command tells the window under which name it stands, so the part it made
                # can be remembered with that name (this slot runs after the command itself)
                a.triggered.connect(lambda checked=False, t=a.text(): self.note_part_title(t))
        self.fill(m, only("3d", lines, arcs, shapes, None, primitives, parts_menu,
                          self.a_text3d)
                  + only("2d", S["line"], S["rectangle"], S["roundrect"], S["circle"],
                         S["ellipse"], S["arc"], S["centerarc"], S["polygon"], None, S["text"],
                         None, self.a_box_joint, self.a_spur_gear, self.a_speaker,
                         self.a_cabinet))

        # ---- Tools
        m = mb.addMenu(tr("&Tools"))
        solids = sub(tr("&Solid Tools"), m, (self.a_intersect, self.a_union, self.a_subtract,
                                             self.a_trim, self.a_split))
        cut_faces = sub(tr("Intersect &Faces"), m, (self.a_cut_face_model, self.a_cut_face_sel))
        threads_menu = sub(tr("&Screw Threads"), m,
                           (self.a_thread, self.a_thread_ext, self.a_thread_int,
                            self.a_thread_bolt, self.a_thread_nut))
        modify = sub(tr("&Modify"), m, (self.a_face_text, self.a_wrap_text, self.a_face_texture))
        align = sub(tr("&Align"), m, tuple(self.sheet_align_actions.values()))
        distribute = sub(tr("&Distribute"), m, tuple(self.sheet_distribute_actions.values()))
        self.fill(m, only("3d", T["select"], T["eraser"], T["paint"], None,
                          T["move"], T["rotate"], T["scale"], None,
                          T["pushpull"], self.a_follow_me, T["offset"], None,
                          self.a_fillet, self.a_chamfer, None,
                          solids, cut_faces, self.a_shell, self.a_simplify, None,
                          threads_menu, self.a_screw_hole, modify, self.a_seam, None,
                          T["tape"], self.a_protractor, self.a_wall_probe, None,
                          T["text"], None,
                          self.a_to_sheet, self.a_to_laser)
                  + only("2d", S["select"], S["move"], S["rotate"], S["scale"], None,
                         S["offset"], self.a_sheet_round, None,
                         self.a_sheet_union, self.a_sheet_subtract, self.a_sheet_intersect,
                         None, self.a_sheet_join, self.a_sheet_split, None,
                         self.a_mirror_h, self.a_mirror_v, align, distribute, None,
                         self.a_sheet_duplicate, self.a_sheet_duplicate_circle, None,
                          self.a_round_corners, self.a_hinge, self.a_vent_pattern, None,
                          self.a_sheet_to_layer, self.a_sheet_to_model)
                   + (None, self.a_update_links, self.a_unlink))

        # ---- 3D Printing: what only matters for the printer
        m = mb.addMenu(tr("3D &Printing"))
        only("3d", m)
        self.print_tools_menu = m
        self.fill(m, (self.a_print_setup, self.a_check, None,
                      self.a_orient_print, self.a_drop, self.a_center, self.a_arrange,
                      self.a_arrange_plates, None,
                      self.a_cutplane, self.a_cut_join, None,
                      self.a_support_blocker, self.a_support_enforcer, self.a_modifier_volume,
                      self.a_elephant, self.a_mouse_ears, self.a_lattice, None,
                      self.a_clearance_test, self.a_overhang_test, self.a_calibration_cube,
                      self.a_bridge_test, self.a_stringing_test, self.a_first_layer_test,
                      self.a_temperature_tower, self.a_pressure_advance_test,
                      self.a_flow_rate_test, self.a_max_speed_test, self.a_retraction_test,
                      None, self.a_calibrate_filament))

        # ---- Laser and Mill: what only matters for the machine
        m = mb.addMenu(tr("&Laser and Mill"))
        only("2d", m)
        self.laser_menu = m
        printcut = sub(tr("Print and Cut"), m, (self.a_printcut_marks, self.a_printcut_export,
                                                self.a_printcut_align))
        self.fill(m, (self.a_sheet_plaat, self.a_sheet_nest, None,
                      self.a_fit_test, self.a_jigsaw, self.a_puzzle, self.a_fold_box,
                      self.a_topo_map,
                      self.a_slice_stack, self.a_ring_bowl,
                      self.a_sliceform, self.a_drawer_dividers, self.a_wine_rack,
                      self.a_spice_rack,
                      self.a_doll_furniture,
                      self.a_dice_tower,
                      self.a_automaton,
                      self.a_truss_bridge,
                      self.a_xylophone,
                      self.a_name_list,
                      self.a_layered_sign, self.a_bookends, self.a_abacus,
                      self.a_key_rack, self.a_name_train,
                      self.a_toy_car,
                      self.a_marble_run, self.a_trebuchet, self.a_sundial,
                      self.a_picture_frame,
                      self.a_pinhole_camera,
                      self.a_periscope,
                      self.a_shadow_box,
                      self.a_ornament,
                      self.a_mobile,
                      self.a_clock_face, self.a_perpetual_calendar, self.a_advent_calendar,
                      self.a_game_board, self.a_chess_pieces,
                      self.a_kumiko, self.a_celtic, self.a_maze,
                      self.a_material_test, self.a_spiro, self.a_polygon_box, self.a_birdhouse,
                      self.a_bird_feeder, self.a_insect_hotel, self.a_bat_box,
                      self.a_lantern,
                      self.a_napkin,
                      self.a_tissuebox,
                      None,
                      self.a_holding_tabs, self.a_flatpack, self.a_split_tiles, self.a_stencil,
                      printcut, self.a_stamp, self.a_edge_lit, self.a_dogbone_corners,
                      self.a_make_inlay, None,
                      self.a_job_estimate, None, self.a_laser_controller,
                      self.a_cnc_controller))

        # ---- Window and Help
        m = mb.addMenu(tr("&Window"))
        self.standard_menu = QMenu(tr("Default &Tray"), m)
        self.fill(m, (self.standard_menu, None, self.a_model_info, self.a_prefs, None,
                      self.a_printer_status, self.a_bed_mesh, self.a_print_queue, self.a_spools,
                      self.a_print_history))

        m = mb.addMenu(tr("&Help"))
        self.fill(m, (self.a_welcome, self.a_help, None, self.a_updates, None, self.a_sponsor,
                      self.a_about))
        self._show_mode_menus(getattr(self, "mode", "3d"))

    def refresh_stencil(self):
        """Make Stencil…, Rubber Stamp…, Edge-Lit Sign… and Split into Tiles… only work on
        closed shapes: they are out of reach without them."""
        closed = any(p.closed and len(p.pts) >= 3
                     for p in self.sheet_view.selected_paths())
        a = getattr(self, "a_stencil", None)
        if a is not None:
            a.setEnabled(closed)
        b = getattr(self, "a_split_tiles", None)
        if b is not None:
            b.setEnabled(closed)
        c = getattr(self, "a_stamp", None)
        if c is not None:
            c.setEnabled(closed)
        e = getattr(self, "a_edge_lit", None)
        if e is not None:
            e.setEnabled(closed)

    def refresh_flatpack(self):
        """Flat-Pack Joint… needs exactly one closed shape and one two-point line: it is out
        of reach with any other selection."""
        a = getattr(self, "a_flatpack", None)
        if a is not None:
            a.setEnabled(self.flatpack_ready())

    def _show_mode_menus(self, mode):
        """Only the commands of the mode: the model's in 3D, the worksheet's in 2D.

        A hidden command also gives up its shortcut, so a key of the model never acts on
        the worksheet or the other way round. Qt folds the separators that are left over."""
        for act, want in getattr(self, "_menu_modes", {}).values():
            act.setVisible(want == mode)
        # and of the tab: no printer in CNC, no dogbones for the laser, no kerf test and
        # laser time for the mill
        workspace = workspaces.normal(getattr(self, "workspace", workspaces.DESIGN))
        menu = getattr(self, "print_tools_menu", None)
        if menu is not None and mode == "3d" and workspace == workspaces.CNC:
            menu.menuAction().setVisible(False)
        away = {workspaces.LASER: ("a_dogbone_corners", "a_make_inlay"),
                workspaces.CNC: ("a_fit_test", "a_job_estimate")}.get(workspace, ())
        for name in ("a_dogbone_corners", "a_fit_test", "a_job_estimate", "a_make_inlay"):
            a = getattr(self, name, None)
            if a is not None and getattr(self, "_menu_modes", None) is not None:
                a.setVisible(name not in away)

    @staticmethod
    def flat_actions(menu):
        """The commands of a menu and of its submenus, in the order the menu shows them."""
        out = []
        for a in menu.actions():
            if a.isSeparator():
                continue
            if a.menu() is not None:
                out.extend(MainWindow.flat_actions(a.menu()))
            else:
                out.append(a)
        return out

    def parts_category(self, title):
        """The submenu of one category of Draw > Parts, by its English name without the
        mnemonic (`PART_CATEGORIES`); None when this window has no such category."""
        return getattr(self, "_parts_categories", {}).get(title)

    # ------------------------------------------------------------ part favourites
    def note_part_title(self, text):
        """Slot on every command of Draw > Parts: when that command just made a part, the
        part stands under this menu text, so `Add Last Part to Favourites…` can name it.

        The commands themselves were connected before this slot, so they have run when it is
        called; `_part_titled` keeps one part from being counted twice."""
        made = getattr(self, "_part_made", 0)
        part = getattr(self, "_last_part", None)
        if part is None or made == getattr(self, "_part_titled", -1):
            return
        part["title"] = clean_text(text)
        self._part_titled = made
        self.a_fav_add.setEnabled(True)

    def update_favourites_menu(self):
        """Draw > Parts > Favourites: the parts that were kept, in the order of the manage
        dialog, under the two commands that add and manage them. An empty list says so in
        words, so the submenu is never a dead end."""
        menu = self.favourites_menu
        menu.clear()
        self.a_fav_add.setEnabled(getattr(self, "_last_part", None) is not None)
        menu.addAction(self.a_fav_add)
        if self.settings.part_favourites:
            menu.addSeparator()
            for item in self.settings.part_favourites:
                a = QAction(item["name"].replace("&", "&&"), menu)
                self.tool_tip(a, tr("Make the {part} again, with the settings of this favourite")
                              .format(part=item["title"] or item["name"]))
                a.triggered.connect(lambda checked=False, it=item: self.place_part_favourite(it))
                menu.addAction(a)
        else:
            menu.addAction(self.a_fav_none)
        menu.addSeparator()
        menu.addAction(self.a_fav_manage)

    def add_part_favourite(self, checked=False):
        """Draw > Parts > Favourites > Add Last Part to Favourites…: keep the part that was
        made last, with the settings it was made with, under a name of the maker's own."""
        part = getattr(self, "_last_part", None)
        if part is None:
            return
        if len(self.settings.part_favourites) >= part_favourites.MAX_FAVOURITES:
            QMessageBox.information(
                self, tr("Favourites"),
                tr("{n} favourites is the most there can be. Take one off with Manage "
                   "Favourites… first.").format(n=part_favourites.MAX_FAVOURITES))
            return
        what = part["title"] or part_favourites.part_name(part["method"])
        name, ok = QInputDialog.getText(self, tr("Add to Favourites"),
                                        tr("Name of this favourite"), text=what)
        self.setFocus()
        name = name.strip()[:part_favourites.MAX_NAME]
        if not ok or not name:
            return
        item = part_favourites.copy(part)
        item["name"] = name
        self.settings.part_favourites.append(item)
        self.settings.save()
        self.update_favourites_menu()
        self.view.set_status(tr("{name} is added to the favourites.").format(name=name))

    def manage_part_favourites(self, checked=False):
        """Draw > Parts > Favourites > Manage Favourites…: rename the parts that are kept,
        take some off and put the others in the order you want."""
        dlg = FavouritesDialog(self)
        if dlg.exec() != QDialog.Accepted:
            return
        self.settings.part_favourites = dlg.favourites()
        self.settings.save()
        self.update_favourites_menu()

    def _build_toolbars(self):
        self._dropdown_buttons = {}
        self._toolbar_tool_icons = {}
        T = self.tool_actions

        tb = QToolBar(tr("Getting Started"))
        tb.setObjectName("gettingstarted")
        tb.setIconSize(QSize(24, 24))
        self.tb_main = tb
        for a in (T["select"], T["eraser"], T["line"], self.a_arc2, T["rectangle"],
                  T["pushpull"], T["offset"], T["move"], T["rotate"], T["scale"], None,
                  T["tape"], T["text"], T["paint"], None,
                  T["orbit"], T["pan"], T["zoom"], self.a_extents, None,
                  self.a_check, self.a_print):
            tb.addSeparator() if a is None else tb.addAction(a)
        self.addToolBar(Qt.TopToolBarArea, tb)
        self._add_dropdown(tb, T["line"], (T["line"], self.a_freehand))
        self._add_dropdown(tb, self.a_arc2, (self.a_arc, self.a_arc2, self.a_arc3, self.a_pie))
        self._add_dropdown(tb, T["rectangle"], (T["rectangle"], self.a_rotrect, T["circle"], T["polygon"]))

        tools = QToolBar(tr("Large Tool Set"))
        tools.setObjectName("tools")
        tools.setIconSize(QSize(28, 28))
        self.tb_tools = tools
        for n in ("select", "eraser", "paint", None, "line", "rectangle", "circle", "polygon",
                  "text", None, "pushpull", "offset", "move", "rotate", "scale", None, "tape",
                  None, "orbit", "pan", "zoom"):
            tools.addSeparator() if n is None else tools.addAction(self.tool_actions[n])
        tools.addAction(self.a_extents)
        self.addToolBar(Qt.LeftToolBarArea, tools)
        tools.hide()

        self._build_print_tools_toolbar()
        self._build_sheet_toolbar()

    def _sheet_bar(self, name, title, new_column=False):
        """One of the toolbars of the worksheet on the left; made once, hidden in 3D.
        With `new_column` it starts a column of its own next to the previous one."""
        bar = self.findChild(QToolBar, name)
        if bar is None:
            bar = QToolBar(title)
            bar.setObjectName(name)
            bar.setIconSize(QSize(24, 24))
            if new_column:
                self.addToolBarBreak(Qt.LeftToolBarArea)
            self.addToolBar(Qt.LeftToolBarArea, bar)
        return bar

    def _build_sheet_toolbar(self):
        """The toolbars of the worksheet: three columns on the left, only in 2D mode.

        One column with every button would be taller than the window, and Qt then folds
        the rest behind an arrow that closes again as soon as the mouse leaves it. So:
        drawing, editing, and what is for the laser or the mill, side by side."""
        T = self.sheet_tool_actions
        bars = (
            ("SheetToolbar", tr("2D Worksheet"),
             (T["select"], T["move"], T["rotate"], T["scale"], None,
              T["line"], T["rectangle"], T["roundrect"], T["circle"], T["ellipse"],
              T["arc"], T["centerarc"], T["polygon"], T["text"], None,
              T["offset"], self.a_sheet_round, self.a_sheet_grid, None,
              self.a_extents)),
            ("SheetEditToolbar", tr("2D Editing"),
             (self.a_sheet_union, self.a_sheet_subtract, self.a_sheet_intersect, None,
              self.a_sheet_join, self.a_sheet_split, None,
              self.a_mirror_h, self.a_mirror_v, self.a_sheet_align,
              self.a_sheet_distribute, self.a_sheet_duplicate,
              self.a_sheet_duplicate_circle, None,
              self.a_round_corners, self.a_hinge, self.a_vent_pattern, None,
              self.a_sheet_to_layer)),
            ("LaserToolbar", tr("Laser and Mill"),
             (self.a_sheet_plaat, self.a_sheet_nest, None,
              self.a_box_joint, self.a_lantern, self.a_spur_gear, self.a_fit_test,
              self.a_speaker,
              self.a_birdhouse, None,
              self.a_holding_tabs, self.a_dogbone_corners, self.a_make_inlay, None,
              self.a_sheet_to_model, self.a_job_estimate)),
        )
        made = []
        for name, title, items in bars:
            bar = self._sheet_bar(name, title, new_column=bool(made))
            if not bar.actions():
                for a in items:
                    bar.addSeparator() if a is None else bar.addAction(a)
            made.append(bar)
        self.tb_sheet, self.tb_sheet_edit, self.tb_laser = made
        self._fill_machine_toolbar()
        edit = self.tb_sheet_edit
        if self.a_sheet_align not in self._dropdown_buttons:
            self._add_dropdown(edit, self.a_sheet_align,
                               tuple(self.sheet_align_actions.values()))
            self._add_dropdown(edit, self.a_sheet_distribute,
                               tuple(self.sheet_distribute_actions.values()))
            self._add_layer_dropdown(edit, self.a_sheet_to_layer)
        for bar in made:
            bar.hide()      # SketchUp shows no toolbar on the left by default

    def machine_toolbar_actions(self, workspace=None) -> tuple:
        """The third column on the left in 2D, per tab: what the laser needs in Laser
        (the kerf test and the time of the job), what the mill needs in CNC (the
        dogbones), and in Design what makes parts for either."""
        workspace = workspaces.normal(workspace or self.workspace)
        if workspace == workspaces.LASER:
            return (self.a_sheet_plaat, self.a_sheet_nest, None,
                    self.a_box_joint, self.a_lantern, self.a_spur_gear, self.a_fit_test,
                    self.a_speaker,
                    self.a_birdhouse, None,
                    self.a_holding_tabs, None, self.a_job_estimate)
        if workspace == workspaces.CNC:
            return (self.a_sheet_plaat, self.a_sheet_nest, None,
                    self.a_box_joint, self.a_lantern, self.a_spur_gear, self.a_speaker,
                    self.a_birdhouse, None,
                    self.a_holding_tabs, self.a_dogbone_corners, self.a_make_inlay)
        return (self.a_sheet_plaat, self.a_sheet_nest, None,
                self.a_box_joint, self.a_lantern, self.a_spur_gear, self.a_speaker,
                self.a_birdhouse, None,
                self.a_sheet_to_model)

    def _fill_machine_toolbar(self):
        """Fill the third column on the left with the commands of the tab."""
        bar = getattr(self, "tb_laser", None)
        if bar is None:
            return
        workspace = workspaces.normal(self.workspace)
        if getattr(self, "_machine_toolbar_for", None) == workspace:
            return
        self._machine_toolbar_for = workspace
        bar.clear()
        bar.setWindowTitle(tr("Laser") if workspace == workspaces.LASER else
                           tr("Mill") if workspace == workspaces.CNC else tr("Sheet and Parts"))
        for a in self.machine_toolbar_actions(workspace):
            bar.addSeparator() if a is None else bar.addAction(a)

    def _show_workspace_toolbars(self):
        """The toolbars of the tab: the modelling tools on the right only in Design, the
        third column on the left as the laser or the mill wants it, and the 3D milling of
        the model only in the CNC tab with the model on the screen."""
        self._fill_machine_toolbar()
        milling = self.workspace == workspaces.CNC and self.mode == "3d"
        if milling:
            self.mill3d_toolbar().show()
        elif getattr(self, "tb_mill3d", None) is not None:
            self.tb_mill3d.hide()
        if getattr(self, "a_mill3d", None) is not None:
            self.a_mill3d.setVisible(milling)
        if getattr(self, "a_cam_workspace", None) is not None:
            self.a_cam_workspace.setVisible(milling)
        bar = getattr(self, "tb_print", None)
        if bar is None or self.mode != "3d":
            return
        design = self.workspace == workspaces.DESIGN
        if not design and not bar.isHidden():
            bar.hide()
            self._model_tools_away = True
        elif design and getattr(self, "_model_tools_away", False):
            bar.show()
            self._model_tools_away = False

    def _sheet_toolbars(self):
        return [bar for bar in (getattr(self, "tb_sheet", None),
                                getattr(self, "tb_sheet_edit", None),
                                getattr(self, "tb_laser", None)) if bar is not None]

    def _add_layer_dropdown(self, tb, action):
        """Button with a drop-down menu of the layers; the menu is filled each time it opens."""
        btn = tb.widgetForAction(action)
        if not isinstance(btn, QToolButton):
            return
        menu = QMenu(btn)
        menu.aboutToShow.connect(lambda m=menu: self._fill_layer_menu(m))
        btn.setMenu(menu)
        btn.setPopupMode(QToolButton.MenuButtonPopup)
        self._dropdown_buttons[action] = btn

    def _fill_layer_menu(self, menu):
        """The "To Layer" menu: one line per layer of the worksheet."""
        menu.clear()
        for name, lay in self.doc.sheet.layers.items():
            a = menu.addAction(f"{name}   —   {OP_LABELS.get(lay.op, lay.op)}")
            a.setIcon(swatch(lay.color or "#000000", 14))
            if lay.locked:
                a.setEnabled(False)
                a.setToolTip(tr("This layer is locked"))
            a.triggered.connect(lambda checked=False, n=name: self.move_selection_to_layer(n))
        if not self.doc.sheet.layers:
            menu.addAction(tr("(no layers)")).setEnabled(False)

    def sheet_op(self, op):
        """An operation on the selection: Union, Subtract or Intersect."""
        self.set_mode("2d")
        return self.sheet_view.sheet_boolean(op)

    def set_sheet_grid_snap(self, checked):
        self.sheet_view.set_grid_snap(checked)

    def set_sheet_round_join(self, checked):
        self.sheet_view.set_offset_round(checked)

    def move_selection_to_layer(self, name=None) -> bool:
        """"To Layer": the selection to the active layer, or to the chosen layer."""
        self.set_mode("2d")
        sel = self.sheet_view.selected_paths()
        if not sel:
            self.hint.setText(tr("First select the outlines that should go to a layer."))
            return False
        if name is None:
            name = self.sheet_view.draw_layer()
            if all(p.layer == name for p in sel):
                self.hint.setText(tr("Those outlines are already on layer {name}; choose another "
                                     "layer with the arrow.").format(name=name))
                return False
        return self.sheet_view.move_to_layer(name)

    def laser_controller(self):
        """Laser and Mill > Laser Controller…: the Laser tab, with the board next to the
        worksheet.

        One controller per Volura, kept between the calls so a job that runs is not lost
        by looking at something else. It asks the worksheet for its G-code when the user
        asks for it; nothing of the drawing is read while the cable works.
        """
        self.set_workspace(workspaces.LASER)
        return self.machine_panel(workspaces.LASER)

    def job_estimate_dialog(self):
        """Edit > Job Estimate…: what the worksheet takes on the laser, per layer."""
        sheet = self.doc.sheet
        if not sheet.paths:
            self.hint.setText(tr("The worksheet is empty."))
            self.setFocus()
            return None
        JobEstimateDialog(job_estimate(sheet), self).exec()
        self.setFocus()

    def open_layers_panel(self):
        """Window > Default Tray > Layers: color, operation and settings per layer."""
        self.tray.show()
        self.tray.raise_()
        self.tray.open_panel(tr(PANEL_LAYERS))
        self.layers_panel.refresh()

    # ------------------------------------------------------------ round corners
    def apply_round_corners(self, options):
        """The rounded copy of every selected path that has a corner: one undo step.

        Open and closed paths both count, and the two end points of an open path stay where
        they are. Each path is replaced by its copy on the same layer with the same source
        number, so a part still moves and nests as one. A path whose corners are all blunter
        than the arc needs is left alone, and when nothing changes there is no undo step.

        A contour from an import easily has tens of thousands of points, so from
        `BACKGROUND_ROUND_POINTS` on the copies are made in the background, like the placing
        of a big drawing on the sheet.
        """
        sel = self.sheet_view.selected_paths()
        self.set_mode("2d")
        sheet = self.doc.sheet
        radius = float(options["radius"])

        def work(report):
            out = {}
            for i, p in enumerate(sel):
                if i:
                    report(i / len(sel))
                out[id(p)] = sheettools.round_corners(p.pts, radius, closed=p.closed)
            return out

        if sum(len(p.pts) for p in sel) >= self.BACKGROUND_ROUND_POINTS:
            job = background.run(self, work, text=tr("Rounding the corners…"), wait=True)
            if job.was_cancelled:
                self.hint.setText(tr("Rounding the corners was cancelled."))
                return None
            if job.error is not None:
                QMessageBox.critical(self, tr("Round Corners Failed"), str(job.error))
                return None
            copies = job.result
        else:
            copies = work(lambda *args: None)
        replacements, rounded, blunt = {}, 0, 0
        for p in sel:
            pts = copies[id(p)]
            if np.array_equal(pts, np.asarray(p.pts, dtype=float)):
                blunt += 1
                continue
            replacements[id(p)] = pts
            rounded += 1
        if not rounded:
            self.hint.setText(trn("{n} path has no corners to round.",
                                  "{n} paths have no corners to round.", blunt).format(n=blunt)
                              if blunt else tr("Nothing to round."))
            return None
        self.doc.checkpoint()
        live = set(replacements)
        keep, fresh = [], []
        for p in sheet.paths:
            if id(p) not in live:
                keep.append(p)
                continue
            q = VPath(np.asarray(replacements[id(p)], dtype=float), p.closed, p.layer, p.filled,
                      p.rule, p.src, {})
            keep.append(q)
            fresh.append(q)
        sheet.paths = keep
        self.doc.notify()
        self.sheet_view.set_selection(fresh)
        self.sheet_view._refresh_outside(announce=False)
        self.hint.setText(trn("{n} path rounded.", "{n} paths rounded.", rounded)
                          .format(n=rounded))
        return fresh

    # ------------------------------------------------------------ dogbone corners
    def apply_dogbone_corners(self, options):
        """The relieved copy of every selected closed contour: one undo step.

        A round cutter leaves a fillet of its own radius in every inside corner of the
        material, so a square tab does not fit into a milled square slot; the relief that
        clears such a corner is a circle of the cutter. Only closed contours count and each
        is replaced by its copy on the same layer with the same source number, so a part
        still moves and nests as one.

        Whether the material lies inside a contour comes from its nesting depth over all the
        closed paths of its own layer on the sheet, exactly as the holding tabs find their
        holes: an even depth is an outer boundary of a part (a reflex vertex is an inside
        corner), an odd depth a hole or slot (there a convex vertex is one). A contour
        without inside corners is left alone, and when nothing changes there is no undo step.

        A contour from an import easily has tens of thousands of points, so from
        `BACKGROUND_DOGBONE_POINTS` on the copies are made in the background, like rounding
        the corners of the same selection.
        """
        sel = [p for p in self.sheet_view.selected_paths() if p.closed and len(p.pts) >= 3]
        skipped = len(self.sheet_view.selected_paths()) - len(sel)
        self.set_mode("2d")
        sheet = self.doc.sheet
        tool_d = float(options["tool_d"])
        depths = {}
        by_layer = {}
        for p in sheet.paths:
            if p.closed and len(p.pts) >= 3:
                by_layer.setdefault(p.layer, []).append(p)
        for group in by_layer.values():
            for p, d in zip(group, cam.nesting_depth(group)):
                depths[id(p)] = d

        def work(report):
            out = {}
            for i, p in enumerate(sel):
                if i:
                    report(i / len(sel))
                inside = depths.get(id(p), 0) % 2 == 0
                pts = sheettools.dogbone_corners(p.pts, tool_d, material_inside=inside)
                out[id(p)] = (pts, len(sheettools.dogbone_spots(p.pts, tool_d,
                                                                material_inside=inside)))
            return out

        if sum(len(p.pts) for p in sel) >= self.BACKGROUND_DOGBONE_POINTS:
            job = background.run(self, work, text=tr("Cutting the dogbones…"), wait=True)
            if job.was_cancelled:
                self.hint.setText(tr("Cutting the dogbones was cancelled."))
                return None
            if job.error is not None:
                QMessageBox.critical(self, tr("Dogbone Corners Failed"), str(job.error))
                return None
            copies = job.result
        else:
            copies = work(lambda *args: None)
        replacements, corners, plain = {}, 0, 0
        for p in sel:
            pts, made = copies[id(p)]
            if not made:
                plain += 1
                continue
            replacements[id(p)] = pts
            corners += made
        notes = []
        if corners:
            notes.append(trn("{n} inside corner got a dogbone.",
                             "{n} inside corners got a dogbone.", corners).format(n=corners))
        elif plain:
            notes.append(trn("{n} contour has no inside corners.",
                             "{n} contours have no inside corners.", plain).format(n=plain))
        if skipped:
            notes.append(trn("{n} path was skipped (not a closed contour).",
                             "{n} paths were skipped (not a closed contour).", skipped)
                         .format(n=skipped))
        if not corners:
            self.hint.setText(" ".join(notes) if notes else tr("Nothing to dogbone."))
            return None
        self.doc.checkpoint()
        live = set(replacements)
        keep, fresh = [], []
        for p in sheet.paths:
            if id(p) not in live:
                keep.append(p)
                continue
            q = VPath(np.asarray(replacements[id(p)], dtype=float), p.closed, p.layer, p.filled,
                      p.rule, p.src, {})
            keep.append(q)
            fresh.append(q)
        sheet.paths = keep
        self.doc.notify()
        self.sheet_view.set_selection(fresh)
        self.sheet_view._refresh_outside(announce=False)
        self.hint.setText(" ".join(notes))
        return fresh

    def _build_print_tools_toolbar(self):
        """The 'Print Tools' toolbar on the right; other features can add buttons to it too."""
        bar = self.findChild(QToolBar, "PrintToolsToolbar")
        if bar is None:
            bar = QToolBar(tr("Print Tools"))
            bar.setObjectName("PrintToolsToolbar")
            bar.setIconSize(QSize(24, 24))
            self.addToolBar(Qt.RightToolBarArea, bar)
        self.tb_print = bar
        have = {id(a) for a in bar.actions()}
        todo = [a for a in (self.a_thread, self.a_thread_ext, self.a_thread_int,
                            self.a_thread_bolt, self.a_thread_nut, self.a_cutplane,
                            self.a_cut_join, self.a_fillet, self.a_chamfer)
                if id(a) not in have]
        if todo and bar.actions():
            bar.addSeparator()
        for a in todo:
            bar.addAction(a)

    def _add_dropdown(self, tb, action, items):
        """Give a toolbar button a SketchUp-style drop-down with the related drawing tools."""
        btn = tb.widgetForAction(action)
        if not isinstance(btn, QToolButton):
            return
        menu = QMenu(btn)
        for a in items:
            menu.addAction(a)
            if a.isEnabled():
                a.triggered.connect(
                    lambda checked=False, ic=a.icon(), act=action, b=btn: self._remember_tool_icon(act, b, ic))
        btn.setMenu(menu)
        btn.setPopupMode(QToolButton.MenuButtonPopup)
        self._dropdown_buttons[action] = btn

    def _remember_tool_icon(self, action, btn, ic):
        self._toolbar_tool_icons[action] = ic
        btn.setIcon(ic)

    def show_toolbar_dialog(self):
        dlg = QDialog(self)
        dlg.setWindowTitle(tr("Toolbars"))
        lay = QVBoxLayout(dlg)
        lay.addWidget(QLabel(tr("Show or hide the toolbars:")))
        for bar, label in ((self.tb_main, tr("Getting Started")), (self.tb_tools, tr("Large Tool Set")),
                           (getattr(self, "tb_print", None), tr("Print Tools")),
                           (getattr(self, "tb_sheet", None), tr("2D Worksheet")),
                           (getattr(self, "tb_sheet_edit", None), tr("2D Editing")),
                           (getattr(self, "tb_laser", None), tr("Laser and Mill"))):
            if bar is None:
                continue
            cb = QCheckBox(label)
            cb.setChecked(not bar.isHidden())
            cb.toggled.connect(bar.setVisible)
            lay.addWidget(cb)
        bb = QDialogButtonBox(QDialogButtonBox.Ok)
        bb.accepted.connect(dlg.accept)
        lay.addWidget(bb)
        dlg.exec()

    def _build_docks(self):
        """One dock on the right: the Default Tray with the collapsible panels."""
        self.materials = MaterialsPanel(self)
        self.colors_panel = ColorsPanel(self)
        self.info = EntityInfoPanel(self)
        self.outliner = OutlinerPanel(self)
        self.print_panel = PrintCheckPanel(self)
        self.layers_panel = LayersPanel(self)
        self.section_panel = SectionPanel(self)
        self.tray = Tray(((tr(PANEL_INFO), self.info), (tr(PANEL_COLORS), self.colors_panel),
                          (tr(PANEL_MATERIALS), self.materials),
                          (tr(PANEL_OUTLINER), self.outliner)),
                         open_panels=(tr(PANEL_INFO), tr(PANEL_COLORS), tr(PANEL_MATERIALS)),
                         parent=self,
                         extra_panels=((tr(PANEL_PRINT_CHECK), self.print_panel),
                                       (tr(PANEL_LAYERS), self.layers_panel),
                                       (tr(PANEL_SECTION), self.section_panel)))
        self.addDockWidget(Qt.RightDockWidgetArea, self.tray)
        self.resizeDocks([self.tray], [TRAY_WIDTH], Qt.Horizontal)
        self._build_tray_menu()
        self._show_layers_panel(False)
        self.info.refresh()
        self.outliner.refresh()

    def _build_tray_menu(self):
        """Window > Default Tray: an item per panel that opens/closes that panel."""
        self.tray_actions = {}
        english = {tr(p): p for p in PANELS}
        for title in list(self.tray.panel_titles) + list(self.tray.extra_titles):
            a = self.act(f"&{title}", lambda checked=False, t=title: self.tray.toggle_panel(t),
                         checkable=True)
            # the shortcut path uses the English title, whatever the language
            a.setProperty(SOURCE_TEXT, f"&{english.get(title, title)}")
            a.setChecked(self.tray.is_open(title))
            self.tray_actions[title] = a
            self.standard_menu.addAction(a)
        self.tray.panel_toggled.connect(self.on_tray_panel_toggled)
        show = self.tray.toggleViewAction()
        show.setText(tr("&Show Default Tray"))
        self.standard_menu.addAction(show)

    def on_tray_panel_toggled(self, title, is_open):
        a = self.tray_actions.get(title)
        if a is not None and a.isChecked() != is_open:
            a.setChecked(is_open)
        if title == tr(PANEL_PRINT_CHECK):
            if is_open:
                self.print_panel.refresh()
            else:
                self.print_panel.clear_marks()
        if title == tr(PANEL_LAYERS) and is_open:
            self.layers_panel.refresh()

    def open_print_check(self):
        """Window > Default Tray > Print Check: open the panel and check the model."""
        self.tray.show()
        self.tray.raise_()
        if self.tray.is_open(tr(PANEL_PRINT_CHECK)):
            self.print_panel.refresh()
        else:
            self.tray.open_panel(tr(PANEL_PRINT_CHECK))   # opening runs the check through the toggle
        self.view.update()

    # ------------------------------------------------------------ shortcuts
    def assign_shortcut(self, path, sequence, ask=True):
        """Preferences > Shortcuts > '+': the shortcut goes to this command."""
        action = self.command_paths().get(path)
        seq = QKeySequence(sequence)
        if action is None or seq.isEmpty():
            return False
        text = seq.toString(QKeySequence.PortableText)
        current = self.sequence_texts(action)
        if text in current:
            return True
        other = self.action_using(text, skip=action)
        if other is not None:
            if ask and QMessageBox.question(
                    self, tr("Shortcut in Use"),
                    tr("{key} is now the shortcut of '{command}'.\n\nDo you want to move that "
                       "shortcut here?").format(key=seq.toString(QKeySequence.NativeText),
                                                command=clean_text(other.text()))
            ) != QMessageBox.Yes:
                return False
            self.change_shortcuts(other, [t for t in self.sequence_texts(other) if t != text])
        self.change_shortcuts(action, current + [text])
        return True

    # ------------------------------------------------------------ dialogs
    def model_info(self, page=0):
        """Window > Model Info; File > Printer Setup lands on the Print Bed page."""
        dlg = ModelInfoDialog(self, page)
        dlg.exec()
        return dlg

    def print_setup(self):
        """File > Printer Setup: Model Info, page Print Bed (SketchUp)."""
        return self.model_info("Print Bed")

    def preferences(self, checked=False):
        """Window > Preferences: General, Display, Drawing, Printers, 3D Mouse, AI assistant
    and Shortcuts."""
        dlg = PreferencesDialog(self)
        dlg.exec()
        return dlg

    def printer_status(self):
        """Window > Printer Status: what the printers on the network are doing now.

        Modeless, so a print can be watched while the model is worked on. One window per
        Volura: calling it again brings the window there is to the front. It asks every
        printer every five seconds in the background, and only while it is on the screen.
        """
        from .printer_status import PrinterStatusWindow
        panel = getattr(self, "_printer_status", None)
        if panel is None:
            panel = self._printer_status = PrinterStatusWindow(self)
        panel.show()
        panel.raise_()
        panel.activateWindow()
        return panel

    def refresh_printer_status(self):
        """Preferences > Printers changed the list: the status window takes the rows anew."""
        panel = getattr(self, "_printer_status", None)
        if panel is not None:
            panel.reload()

    def bed_mesh(self):
        """Window > Bed Mesh…: how flat the bed of a Klipper printer is, point by point.

        Modeless, like Window > Printer Status. One window per Volura: calling it again brings
        the window there is to the front. It asks the printer that is chosen in its box once when
        it comes on the screen, and again only when you press Refresh, because a bed mesh does
        not change by itself.
        """
        from .bed_mesh_dialog import BedMeshWindow
        panel = getattr(self, "_bed_mesh", None)
        if panel is None:
            panel = self._bed_mesh = BedMeshWindow(self)
        panel.show()
        panel.raise_()
        panel.activateWindow()
        return panel

    def refresh_bed_mesh(self):
        """Preferences > Printers changed the list: the bed mesh window takes its printers anew."""
        panel = getattr(self, "_bed_mesh", None)
        if panel is not None:
            panel.reload()

    def print_queue(self):
        """Window > Print Queue…: the prints that wait for a free printer, and the printers.

        A print on the queue (volura.print_queue) goes to the first printer that is free, and
        starts on nothing before the user said that printer's bed is clear - a printer that just
        finished still has its last print on the bed. Modeless, and it keeps working while the
        window is open; closing that window stops the queue.
        """
        from .print_queue_dialog import PrintQueueWindow
        panel = getattr(self, "_print_queue", None)
        if panel is None:
            panel = self._print_queue = PrintQueueWindow(self)
        panel.show()
        panel.raise_()
        panel.activateWindow()
        return panel

    def refresh_print_queue(self):
        """Preferences > Printers changed the list: the queue takes its printers anew."""
        panel = getattr(self, "_print_queue", None)
        if panel is not None:
            panel.reload()

    def spools(self):
        """Window > Spools…: the rolls of filament on the shelf and what is left on each.

        The print preview takes what a print uses off the spool every filament is pointed
        at and says beforehand whether that spool holds enough, so weighing a spool here is
        what keeps those numbers right.
        """
        from .spools_dialog import SpoolsDialog
        dlg = SpoolsDialog(self)
        dlg.exec()
        return dlg

    def print_history(self):
        """Window > Print History…: every print that was made, and one of them again.

        The print preview writes what became of a print to the history
        (volura.print_history); this list shows them newest first with what they took in
        filament and time, and hands the G-code of one of them to a printer again - the same
        flow the preview uses, so nothing has to be sliced over.
        """
        from .print_history_dialog import PrintHistoryDialog
        dlg = PrintHistoryDialog(self)
        dlg.exec()
        return dlg

    # ------------------------------------------------------------ 3D mouse
    def start_spacemouse(self):
        """Connect the 3D mouse (3DxWare, Raw Input or spacenavd); never in a test."""
        self.spacemouse.stop()
        if is_offscreen() or not self.settings.spacemouse:
            return None
        return self.spacemouse.start(int(self.winId()))

    def show_welcome(self, checked=False):
        """Help > Welcome to Volura: the welcome screen."""
        dlg = WelcomeDialog(self)
        dlg.exec()
        return dlg

    def show_welcome_on_startup(self):
        """Show the welcome screen when the user wants it; never in a test (offscreen)."""
        if is_offscreen() or not welcome_enabled():
            return
        self.show_welcome()

    # ------------------------------------------------------------ files
    def confirm_discard(self):
        if not self.doc.dirty or (not self.doc.groups and not self.doc.root.E
                                  and not self.doc.sheet.paths):
            return True
        r = QMessageBox.question(self, "Volura", tr("Save changes to the current model?"),
                                 QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
        if r == QMessageBox.Save:
            return self.file_save()
        return r == QMessageBox.Discard

    def file_new(self):
        if not self.confirm_discard():
            return
        self.view.tool.reset()
        self.doc.reset()
        self.doc.notify()
        self.update_title()
        self.view.zoom_extents()

    def file_open(self, path=None):
        if not self.confirm_discard():
            return
        if not path:
            path, _ = QFileDialog.getOpenFileName(
                self, tr("Open Model"), self.last_dir(),
                ";;".join([tr("Volura model (*.volura)"), mesh_filter()] + MESH_FILTERS))
        if not path:
            return
        if is_mesh(path):
            self.doc.reset()
            self.import_mesh(path)
            return
        try:
            self.view.tool.reset()
            fileio.load_document(self.doc, path)
        except Exception as e:
            QMessageBox.critical(self, tr("Open Failed"), str(e))
            return
        self.view.engine.cache.warm([g.ents for g in self.doc.groups])
        self.add_recent(path)
        self.doc.notify()
        self.update_title()
        self.view.zoom_extents()

    def file_save(self):
        if not self.doc.path:
            return self.file_save_as()
        self.stamp_plates()
        try:
            fileio.save_document(self.doc, self.doc.path)
        except Exception as e:
            QMessageBox.critical(self, tr("Save Failed"), str(e))
            return False
        self.doc.dirty = False
        self.update_title()
        self.hint.setText(tr("Saved: {path}").format(path=self.doc.path))
        return True

    def file_save_as(self):
        path, _ = QFileDialog.getSaveFileName(self, tr("Save As"), self.last_dir("model.volura"),
                                              tr("Volura model (*.volura)"))
        if not path:
            return False
        if not path.lower().endswith(".volura"):
            path += ".volura"
        self.doc.path = path
        self.add_recent(path)
        return self.file_save()

    def file_save_copy_as(self):
        """Save a copy under another name; the document keeps its own path."""
        name = os.path.basename(self.doc.path) if self.doc.path else "model.volura"
        path, _ = QFileDialog.getSaveFileName(self, tr("Save a Copy As"), self.last_dir(name),
                                              tr("Volura model (*.volura)"))
        if not path:
            return False
        if not path.lower().endswith(".volura"):
            path += ".volura"
        self.stamp_plates()
        try:
            fileio.save_document(self.doc, path)
        except Exception as e:
            QMessageBox.critical(self, tr("Saving the Copy Failed"), str(e))
            return False
        self.add_recent(path)
        self.hint.setText(tr("Copy saved: {path}").format(path=path))
        return True

    def file_import(self):
        vector = tr("Vector drawings") + " (*.svg *.dxf)"
        everything = " ".join(f"*{e}" for e in MESH_EXTENSIONS + vector_import.VECTOR_EXTENSIONS)
        path, _ = QFileDialog.getOpenFileName(
            self, tr("Import"), self.last_dir(),
            ";;".join([tr("All supported files") + f" ({everything})", mesh_filter(), vector]
                      + MESH_FILTERS + ["SVG (*.svg)", "DXF (*.dxf)"]))
        if not path:
            return
        self.import_file(path)

    def import_file(self, path):
        """Import any supported file: a vector drawing or a 3D model."""
        if vector_import.is_vector(path):
            if self.mode == "2d":
                return self.import_vector_to_sheet(path)     # on the worksheet it stays flat
            return self.import_vector_interactive(path)
        return self.import_mesh(path)

    def import_mesh(self, path):
        """Import a 3D model (STL, OBJ, 3MF, ...): every closed volume in it becomes a group.

        The file is read and the groups are built in the background, with a progress bar;
        only adding them to the document happens on the GUI thread. Returns the job."""
        base = os.path.basename(path)
        file_name = os.path.splitext(base)[0]
        default_color = self.settings.current_color

        def read(report):
            # everything heavy happens here, on geometry that is not in the document yet:
            # reading, building the faces and the render and snap cache of a model with
            # tens of thousands of triangles takes seconds
            report(0.0, tr("Reading {name}…").format(name=base))
            volumes, notes = fileio.import_mesh_report(path, lambda f: report(0.3 * f))
            n = sum(v.manifold.num_tri() for v in volumes)
            done, parts = 0.0, []
            for v in volumes:
                share = v.manifold.num_tri() / max(n, 1)
                name = file_name if len(volumes) == 1 else v.name
                color = v.color or default_color

                def step(f, at=done, share=share):
                    report(0.3 + 0.7 * (at + share * f))
                report(0.3 + 0.7 * done, tr("Building {name}…").format(name=name))
                ents = Entities.from_manifold(v.manifold, progress=lambda f: step(0.7 * f))
                step(0.7)
                cache = GeoCache.build(ents)
                step(0.8)
                summary = ops.part_summary(name, color, ents, pool=True)
                parts.append((name, color, ents, cache, summary))
                done += share
            report(1.0, tr("Preparing the view…"))
            removed = sum(v.duplicates for v in volumes)
            loose = sum(v.loose for v in volumes)
            for v in volumes:
                if v.repair is not None and v.repair.changed:
                    name = file_name if len(volumes) == 1 else v.name
                    notes.insert(0, tr("{name} was repaired: {what}").format(
                        name=name, what=", ".join(repair.describe(v.repair))))
            return n, removed, loose, notes, parts

        def imported(result):
            n, removed, loose, notes, parts = result
            self.doc.checkpoint()
            groups = []
            for name, color, ents, cache, summary in parts:
                g = self.doc.add_group(ents, color, name)
                self.view.engine.cache.put(cache)
                self.info.remember_part(g, summary)
                groups.append(g)
            self.doc.active = ROOT
            self.doc.set_selection([("g", g.id, g.id) for g in groups])
            self.doc.notify()
            self.view.zoom_extents()
            said = []
            if len(groups) > 1:
                said.append(tr("{n} parts imported from {name}").format(n=len(groups), name=base))
            if removed:
                said.append(trn("{n} duplicate triangle removed from {name}",
                                "{n} duplicate triangles removed from {name}",
                                removed).format(n=removed, name=base))
            if loose:
                said.append(trn("{n} loose triangle removed from {name}",
                                "{n} loose triangles removed from {name}",
                                loose).format(n=loose, name=base))
            said += notes
            if said:
                self.hint.setText("; ".join(said))
            self._maybe_suggest_scale_up(groups)
            self._maybe_suggest_simplify(groups, n)

        def failed(e):
            QMessageBox.critical(self, tr("Import Failed"), str(e))

        return background.run(self, read, text=tr("Importing…"),
                              on_done=imported, on_error=failed)

    import_stl = import_mesh       # the name the STL import had

    # ------------------------------------------------------------ vector import
    def ask_vector_options(self, drawing, name="Vector"):
        """The 'Import Vector File' dialog; None on cancel, else an options dict."""
        b = drawing.bounds()
        w = (b[2] - b[0]) if b else 0.0
        h = (b[3] - b[1]) if b else 0.0
        dlg = QDialog(self)
        dlg.setWindowTitle(tr("Import Vector File"))
        form = QFormLayout(dlg)
        form.addRow(tr("Dimensions"), QLabel(f"{w:.1f} x {h:.1f} mm"))
        scale = QDoubleSpinBox()
        scale.setRange(0.001, 10000.0)
        scale.setDecimals(4)
        scale.setValue(1.0)
        scale.setSuffix(" x")
        width = QDoubleSpinBox()
        width.setRange(0.01, 100000.0)
        width.setDecimals(3)
        width.setSuffix(" mm")
        width.setValue(w if w > 0 else 1.0)
        width.setEnabled(w > 0)
        anchor = QComboBox()
        anchor.addItem(tr("Middle"), "center")
        anchor.addItem(tr("Bottom left"), "lower_left")
        open_edges = QCheckBox(tr("Import open lines as edges"))
        open_edges.setChecked(True)
        extrude = QCheckBox(tr("Extrude to a volume"))
        height = QDoubleSpinBox()
        height.setRange(-1000.0, 1000.0)
        height.setDecimals(3)
        height.setValue(3.0)
        height.setSuffix(" mm")
        height.setEnabled(False)
        color_state = {"color": self.settings.current_color}
        cbtn = QPushButton()
        cbtn.setIcon(swatch(color_state["color"], 20))
        cbtn.setText(color_state["color"])

        def choose_color():
            c = QColorDialog.getColor(QColor(color_state["color"]), dlg)
            if c.isValid():
                color_state["color"] = c.name()
                cbtn.setIcon(swatch(c.name(), 20))
                cbtn.setText(c.name())
        cbtn.clicked.connect(choose_color)

        updating = {"lock": False}

        def from_scale(val):
            if updating["lock"] or w <= 0:
                return
            updating["lock"] = True
            width.setValue(max(width.minimum(), w * val))
            updating["lock"] = False

        def from_width(val):
            if updating["lock"] or w <= 0:
                return
            updating["lock"] = True
            scale.setValue(max(scale.minimum(), val / w))
            updating["lock"] = False

        scale.valueChanged.connect(from_scale)
        width.valueChanged.connect(from_width)
        extrude.toggled.connect(height.setEnabled)

        form.addRow(tr("Scale factor"), scale)
        form.addRow(tr("Target width"), width)
        form.addRow(tr("Anchor point"), anchor)
        form.addRow("", open_edges)
        form.addRow("", extrude)
        form.addRow(tr("Height"), height)
        form.addRow(tr("Color"), cbtn)
        if drawing.warnings:
            form.addRow(QLabel("\n".join(drawing.warnings)))
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)
        if dlg.exec() != QDialog.Accepted:
            return None
        return {"scale": scale.value(),
                "target_width": (width.value() if w > 0 else None),
                "anchor": anchor.currentData(),
                "open_edges": open_edges.isChecked(),
                "extrude": extrude.isChecked(),
                "height": height.value(),
                "color": color_state["color"],
                "name": name}

    def place_vector(self, drawing, options, plane=None, point=None):
        """Place a drawing directly (without dialog or tool) as one undo step."""
        plane = plane or Plane((0, 0, 0), (0, 0, 1))
        point = np.zeros(3) if point is None else np.asarray(point, dtype=float)
        regios, open_paden = vector_import.prepare(
            drawing, scale=options.get("scale", 1.0),
            target_width=options.get("target_width"),
            anchor=options.get("anchor", "center"))
        if not regios and not open_paden:
            self.view.set_status(tr("There was nothing to import from the vector file."))
            return None
        if not options.get("open_edges", True):
            open_paden = []
        self.doc.checkpoint()
        offset = plane.to_local(point)
        group = None
        try:
            if options.get("extrude"):
                group = vector_import.place_extruded(
                    self.doc, plane, regios, offset, options.get("height", 3.0),
                    options.get("color", self.settings.current_color),
                    options.get("name", "Vector"))
                if options.get("open_edges", True) and open_paden:
                    self.place_faces(self.doc.active_ents(), plane, [], open_paden, offset)
            else:
                self.place_faces(self.doc.active_ents(), plane, regios, open_paden, offset)
        except background.BackgroundCancelled:
            self.doc.undo()
            self.doc.redo_stack.clear()
            return None
        self.doc.active = ROOT
        if group is not None:
            self.doc.set_selection([("g", group.id, group.id)])
        self.doc.notify()
        self.view.zoom_extents()
        return group

    def load_vector(self, path):
        """Read an SVG or DXF in the background, with a progress dialog when it takes a while.

        Returns the drawing, or None after showing the error (or when cancelled)."""
        name = os.path.basename(path)

        def read(report):
            report(None, tr("Reading {name}…").format(name=name))
            return vector_import.load_vector(path)
        job = background.run(self, read, text=tr("Reading {name}…").format(name=name), wait=True)
        if job.error is not None:
            QMessageBox.critical(self, tr("Import Failed"), str(job.error))
        return job.result

    #: from this many points on, a drawing is placed in the background
    BACKGROUND_PLACE_POINTS = 2000

    def place_faces(self, ents, plane, regios, open_paden, offset):
        """`vector_import.place_faces`, for a big drawing off the GUI thread with a progress
        bar: on a copy of `ents`, whose state then replaces that of `ents`. Raises
        BackgroundCancelled when the user cancels, and the error of the placing."""
        points = sum(len(loop) for shape in regios for loop in shape) + sum(
            len(p) for p in open_paden or ())
        if points < self.BACKGROUND_PLACE_POINTS:
            return vector_import.place_faces(ents, plane, regios, open_paden, offset)
        work = ents.copy()

        def place(report):
            report(0.0, tr("Placing the drawing…"))
            return vector_import.place_faces(work, plane, regios, open_paden, offset,
                                             progress=report)
        job = background.run(self, place, text=tr("Placing the drawing…"), wait=True)
        if job.was_cancelled:
            raise background.BackgroundCancelled()
        if job.error is not None:
            raise job.error
        ents.load_state(work.state())
        ents.touch()
        return job.result

    def import_vector(self, path, options=None):
        """Import an SVG/DXF onto the ground; `options` skips the dialog."""
        drawing = self.load_vector(path)
        if drawing is None:
            return None
        if options is None:
            options = self.ask_vector_options(drawing,
                                              os.path.splitext(os.path.basename(path))[0])
            if options is None:
                return None
        return self.place_vector(drawing, options)

    def import_vector_interactive(self, path, drawing=None, name=None):
        """Choose options and place the drawing with the placement tool behind the cursor."""
        if drawing is None:
            drawing = self.load_vector(path)
            if drawing is None:
                return
        if name is None:
            name = os.path.splitext(os.path.basename(path))[0] if path else "Vector"
        options = self.ask_vector_options(drawing, name)
        if options is None:
            return
        regios, open_paden = vector_import.prepare(
            drawing, scale=options["scale"], target_width=options.get("target_width"),
            anchor=options.get("anchor", "center"))
        if not regios and not open_paden:
            self.view.set_status(tr("There was nothing to import from the vector file."))
            return
        options["name"] = name
        self.view.tools["vectorplace"].set_drawing(regios, open_paden, options)
        self.set_tool("vectorplace")

    def add_drawing_to_sheet(self, drawing, message=None, **fields):
        """Put a drawing on the worksheet as one undo step and select the new paths.

        `message` is a translated template with {n} (the number of paths) and `fields`, or a
        (singular, plural) pair of texts to translate; the pair follows that number."""
        if drawing is None or not drawing.paths:
            self.active_view().set_status(tr("There was nothing to add to the worksheet."))
            self.hint.setText(tr("Nothing was added."))
            return None
        self.doc.checkpoint()
        added = self.doc.sheet.merge(drawing)
        self.doc.notify()
        self.set_mode("2d")
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        if message is None:
            message = (tr_noop("{n} outline added to the worksheet"),
                       tr_noop("{n} outlines added to the worksheet"))
        if isinstance(message, tuple):
            message = trn(message[0], message[1], len(added))
        self.hint.setText(message.format(n=len(added), **fields))
        return added

    def import_vector_to_sheet(self, path, drawing=None):
        """File > Import in 2D: the SVG or DXF on the worksheet, in its own place.

        The positions from the file stay as they are and layers with the same name are
        merged; the new paths are selected right away.
        """
        name = os.path.splitext(os.path.basename(path))[0] if path else "Vector"
        if drawing is None:
            drawing = self.load_vector(path)
            if drawing is None:
                return None
        added = self.add_drawing_to_sheet(
            drawing, (tr_noop("{n} outline added from {name}"),
                      tr_noop("{n} outlines added from {name}")), name=name)
        if added is not None and drawing.warnings:
            self.hint.setText(trn("{n} outline added from {name} ({warnings})",
                                  "{n} outlines added from {name} ({warnings})", len(added))
                              .format(n=len(added), name=name,
                                      warnings="; ".join(drawing.warnings)))
        return added

    def import_picture_to_sheet(self, path=None):
        """File > Import > Picture… in 2D: a photograph or a logo on the worksheet.

        The picture is read in the background and then placed at the margin as one undo
        step; nothing else is asked, so the width is the one the worksheet allows and the
        layer is the one that rasters.
        """
        if path is None:
            path, _ = QFileDialog.getOpenFileName(
                self, tr("Import Picture"), self.last_dir(),
                tr("Pictures") + " (*.png *.jpg *.jpeg *.bmp *.gif *.webp *.tif *.tiff)")
            if not path:
                return None
        from .laser_window import image_gray       # QImage reads the file: only here
        name = os.path.basename(path)
        text = tr("Reading {name}…").format(name=name)

        def read(report):
            report(None, text)
            return image_gray(path)
        job = background.run(self, read, text=text, wait=True)
        if job.error is not None:
            QMessageBox.critical(self, tr("Import Failed"), str(job.error))
            return None
        if job.was_cancelled:
            self.hint.setText(tr("Nothing was imported."))
            return None
        return self.add_picture_to_sheet(job.result, name=name)

    def trace_tools_from_photo(self, path=None):
        """File > Import > Trace Tools on Photo… in 2D: the tools of a photo at their size.

        The photo is read and the paper in it looked for in the background; the dialog then
        shows the four corners of the paper and the outlines that are traced from it, and
        what it gives back goes on the worksheet on the cut layer as one undo step, at the
        size the tools have on the paper they were traced from.
        """
        if path is None:
            path, _ = QFileDialog.getOpenFileName(
                self, tr("Trace Tools on Photo"), self.last_dir(),
                tr("Pictures") + " (*.png *.jpg *.jpeg *.bmp *.gif *.webp *.tif *.tiff)")
            if not path:
                return None
        from .laser_window import image_gray       # QImage reads the file: only here
        from .photo_trace_dialog import TracePhotoDialog
        name = os.path.basename(path)
        text = tr("Reading {name}…").format(name=name)

        def read(report):
            report(None, text)
            gray = image_gray(path)
            return gray, photo_trace.find_paper(gray)
        job = background.run(self, read, text=text, wait=True)
        if job.error is not None:
            QMessageBox.critical(self, tr("Import Failed"), str(job.error))
            return None
        if job.was_cancelled:
            self.hint.setText(tr("Nothing was traced."))
            return None
        gray, corners = job.result
        dlg = TracePhotoDialog(self, gray, corners, name)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.photo_trace_paper = options["paper"]
        self.settings.photo_trace_auto = options["level"] is None
        for key in ("clearance", "simplify", "min_area"):
            setattr(self.settings, "photo_trace_" + key, options[key])
        if options["level"] is not None:
            self.settings.photo_trace_level = options["level"]
        self.settings.save()
        added = self.add_traced_tools_to_sheet(options["loops"], name=name)
        self.setFocus()
        return added

    def load_bed_photo(self, path=None):
        """View > Bed Photo > Load Bed Photo…: a photo of the laser bed under the worksheet.

        The photo is read with QImage and turned into RGB pixels; with corners
        remembered the photo is straightened to the bed size at once, without the
        corners dialog, because the same fixed camera takes the next photo from the
        same place. The image stays in memory on the window: it is no part of the
        document and is not saved with the file."""
        if path is None:
            path, _ = QFileDialog.getOpenFileName(
                self, tr("Load Bed Photo"), self.last_dir(),
                tr("Pictures") + " (*.png *.jpg *.jpeg *.bmp)")
            if not path:
                return None
        try:
            img = sheet_image.image_rgb(path)
        except ValueError as e:
            QMessageBox.critical(self, tr("Import Failed"), str(e))
            return None
        self._bed_photo_src = img
        corners = bed_photo.parse_corners(self.settings.bed_photo_corners)
        if corners is not None:
            pts = corners * np.array([img.shape[1], img.shape[0]])
            if (bed_photo.corners_ok(pts, img.shape[1], img.shape[0])
                    and self.apply_bed_photo(pts, self.settings.bed_photo_w,
                                             self.settings.bed_photo_h) is not None):
                self.a_bed_photo_show.setChecked(True)
                self.toggle_bed_photo(True)
                self.hint.setText(tr("The photo of the bed is under the worksheet."))
                self.setFocus()
                return True
        self.bed_corners_dialog()
        return self.sheet_view.bed_photo is not None

    def bed_corners_dialog(self):
        """View > Bed Photo > Set Bed Corners…: where the bed is in the loaded photo.

        The four corners are clicked in order and remembered as fractions of the
        photo, with the bed size, so the next photo from the same camera is
        straightened without this dialog."""
        if self._bed_photo_src is None:
            self.hint.setText(tr("Load a photo of the bed first (View > Bed Photo > Load Bed "
                                 "Photo…)."))
            self.setFocus()
            return None
        img = self._bed_photo_src
        ph, pw = img.shape[:2]
        corners = bed_photo.parse_corners(self.settings.bed_photo_corners)
        if corners is not None:
            corners = corners * np.array([pw, ph])
        # with corners remembered the bed size that goes with them is the default,
        # else the dialog falls back to the sheet size of the worksheet, then 400 × 300
        dlg = BedCornersDialog(self, img, corners=corners,
                               bed_w=self.settings.bed_photo_w if corners is not None else None,
                               bed_h=self.settings.bed_photo_h if corners is not None else None)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        pts, bed_w, bed_h = dlg.values()
        self.remember_bed_corners(pts, bed_w, bed_h)
        made = self.apply_bed_photo(pts, bed_w, bed_h)
        if made is not None:
            self.a_bed_photo_show.setChecked(True)
            self.toggle_bed_photo(True)
            self.hint.setText(tr("The photo of the bed is under the worksheet."))
        self.setFocus()
        return made

    def copy_to_sheet(self, options=None):
        """Edit > Copy to 2D Worksheet: the same choices as the 2D export."""
        opts = self.vector_export_options() if options is None else dict(options)
        if opts is None:
            return None
        try:
            drawing = self.vector_export_drawing(opts)
        except Exception as e:
            QMessageBox.critical(self, tr("Copy Failed"), str(e))
            return None
        if not drawing.paths:
            msg = self.vector_export_empty_message(opts, drawing)
            if drawing.warnings:
                msg += "\n\n" + "\n".join(drawing.warnings)
            QMessageBox.information(self, tr("Copy to 2D Worksheet"), msg)
            self.hint.setText(tr("Nothing was copied."))
            return None
        return self.add_drawing_to_sheet(
            drawing, (tr_noop("{n} outline copied to the worksheet"),
                      tr_noop("{n} outlines copied to the worksheet")))

    # ------------------------------------------------------------ 3D and worksheet together
    def send_selection_to_sheet(self, layer=None, face=None):
        """The 3D selection as an operation on the worksheet: faces at true size,
        selected groups (plates) as a top view.

        `face` is the face (ctx, fid) that was right-clicked, also when it lies in a
        group: then that face goes, not the top view of the whole group (unless it is
        part of a selection of more faces). Without `layer` the layer is asked. The
        outlines go to the right of what is already on the worksheet. If there is no
        sheet thickness yet, the worksheet takes the thickness of the selected plates
        when they are all equally thick.
        """
        if layer is None or isinstance(layer, bool):
            names = [f"{n}   —   {OP_LABELS.get(l.op, l.op)}" for n, l in self._laser_layers()]
            if not names:
                self.hint.setText(tr("The worksheet has no layer with an operation."))
                return None
            choice, ok = QInputDialog.getItem(self, tr("To Laser or Mill"),
                                              tr("On which layer (operation)?"), names, 0, False)
            if not ok:
                return None
            layer = self._laser_layers()[names.index(choice)][0]
        groups = self.doc.selected_groups()
        faces = self._selected_faces()
        if face is not None and tuple(face) not in faces:
            faces = [tuple(face)]
        try:
            if faces:
                drawing = vector_export.drawing_from_faces(
                    self.doc, [("f", c, i) for c, i in faces])
            elif groups:
                drawing = vector_export.drawing_top(self.doc, True)
            else:
                drawing = None
        except Exception as e:
            QMessageBox.critical(self, tr("To Laser or Mill"), str(e))
            return None
        if drawing is None or not drawing.paths:
            self.hint.setText(tr("First select faces or plates (groups) in the model."))
            return None
        sheet = self.doc.sheet
        lay = sheet.layers.get(layer)
        drawing = sheet3d.on_layer(drawing, layer, lay.color if lay else None,
                                   lay.op if lay else None)
        self._place_beside_sheet(drawing)
        if faces:
            thickness = self._face_plate_thickness(faces)
        else:
            thickness = sheet3d.solid_thickness(groups) if groups else None
        added = self.add_drawing_to_sheet(
            drawing, (tr_noop("{n} outline put on layer {layer}"),
                      tr_noop("{n} outlines put on layer {layer}")), layer=layer)
        if added and thickness and not sheet.sheet_thickness:
            sheet.sheet_thickness = thickness
            self.hint.setText(trn("{n} outline put on layer {layer}; sheet thickness {t:g} mm "
                                  "taken over",
                                  "{n} outlines put on layer {layer}; sheet thickness {t:g} mm "
                                  "taken over", len(added))
                              .format(n=len(added), layer=layer, t=thickness))
        if added:
            self._link_sent_to_sheet(added, groups, faces)
        return added

    def sheet_to_model(self, checked=False, thickness=None):
        """Worksheet > Parts to 3D Model: everything that is cut, as a plate.

        Every part becomes its own group with the sheet thickness, at the same X/Y as
        on the worksheet. Parts put into the model an earlier time are replaced; with a
        selection on the worksheet only those parts go.
        """
        sheet = self.doc.sheet
        t = thickness or sheet.sheet_thickness
        if not t:
            t, ok = QInputDialog.getDouble(self, tr("Sheet Thickness"), tr("Thickness of the sheet (mm):"),
                                           sheet3d.DEFAULT_THICKNESS, 0.1, 500.0, 2)
            if not ok:
                return None
        selected = self.sheet_view.selected_paths() if self.mode == "2d" else []
        try:
            plates = sheet3d.part_plates(sheet, t, selected or None)
        except Exception as e:
            QMessageBox.critical(self, tr("Parts to 3D Model"), str(e))
            return None
        if not plates:
            self.hint.setText(tr("There are no closed cutting outlines on the worksheet "
                                 "(layer Cut, Mill or Drill)."))
            return None
        self.doc.checkpoint()
        if not sheet.sheet_thickness:
            sheet.sheet_thickness = float(t)
        live = {g.id for g in self.doc.groups}
        if not selected:
            for gid in [g for g in getattr(self.doc, "sheet_part_groups", ()) if g in live]:
                self.doc.remove_group(gid)
            live = {g.id for g in self.doc.groups}
            self.doc.links = [l for l in self.doc.links if int(l.group) in live]
        groups = [ops.group_from_manifold(self.doc, man, self.settings.current_color, name)
                  for name, man, _src in plates]
        self.doc.sheet_part_groups = ([] if not selected else
                                      [g for g in getattr(self.doc, "sheet_part_groups", ())
                                       if g in live]) + [g.id for g in groups]
        self.doc.set_selection([("g", g.id, g.id) for g in groups])
        self.doc.notify()
        self.set_mode("3d")
        self.view.zoom_extents()
        self._link_parts_to_sheet(groups, plates)
        message = trn("{n} part of {t:g} mm placed in the model",
                      "{n} parts of {t:g} mm placed in the model", len(groups))
        self.hint.setText(message.format(n=len(groups), t=float(t)))
        return groups

    # ------------------------------------------------------------ print and cut
    def print_cut_export(self):
        """Laser and Mill > Print and Cut > Export for Printing…: the artwork as a 1:1 PDF.

        The dialog picks the paper - A4, A3, Letter or a page cut to the drawing - and
        the file dialog the place; `write_print_cut_pdf` in the worksheet mixin then
        writes the filled shapes in their layer colours and the registration marks in
        black, at their true size, so the printer has nothing to guess.
        """
        dlg = PrintCutExportDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        page = dlg.page_key()
        path, _ = QFileDialog.getSaveFileName(self, tr("Export for Printing"),
                                              self.export_name(".pdf"),
                                              tr("PDF files (*.pdf)"))
        if not path:
            self.setFocus()
            return None
        if not os.path.splitext(path)[1]:
            path += ".pdf"
        try:
            n = self.write_print_cut_pdf(path, page)
        except (OSError, ValueError) as e:
            QMessageBox.critical(self, tr("Export Failed"), str(e))
            return None
        self.hint.setText(trn("{n} shape written for printing.",
                              "{n} shapes written for printing.", n).format(n=n))
        self.setFocus()
        return path

    # ------------------------------------------------------------ export for laser and mill
    def export_sheet(self, kind="svg", path=None, options=None):
        """Export > 2D vector on the worksheet: "Export for Laser/Mill".

        Without `path` the dialog asks which layers may go, whether the kerf and cutter
        compensation should be applied and whether every layer gets its own file; with a
        `path` the default choices are used. Raster layers go out filled, the rest as
        hairlines, and the operation and settings of every layer go into the SVG so
        Volura finds them again when reading it.

        `kind` "gcode" writes the same drawing as G-code for a GRBL laser
        (`volura/gcode.py`), with the S maximum, M4 and rotary of the dialog, and says in the
        status bar how long that job takes according to the job estimate. `kind` "mill"
        writes it as G-code for a 2.5D mill (`volura/gcode_mill.py`), with the depth, the
        feed and the spindle of every mill layer, and the time of the milling instead.
        `kind` "vinyl" writes it as HPGL for a drag-knife vinyl cutter (`volura/vinyl.py`),
        with the blade offset, swivel angle, overcut, weed box and weeding lines of the
        dialog. `kind` "pen" writes it for a pen plotter (`volura/pen_plot.py`), as HPGL
        with a pen per layer or as G-code with a servo pen lift, and hatches the closed
        shapes when the dialog asks for it.
        """
        kind = sheet_export_kind(kind)
        if options is None:
            options = (self.sheet_export_options(kind) if path is None
                       else self.default_sheet_export_options())
            if options is None:
                return None
        ext = EXPORT_EXT[kind]
        if kind == "pen":
            ext = pen_export_ext(options.get("format"))
        names = [n for n in (options.get("layers") or ()) if n in self.doc.sheet.layers]
        if not names:
            QMessageBox.information(self, tr("Export for Laser/Mill"),
                                    tr("Choose at least one layer with an operation. A layer set "
                                       "to \"None\" or a hidden layer does not go along."))
            self.hint.setText(tr("Nothing was exported."))
            return None
        try:
            drawing = self.sheet_export_drawing(options)
        except Exception as e:
            QMessageBox.critical(self, tr("Export Failed"), str(e))
            return None
        if not drawing.paths:
            QMessageBox.information(self, tr("Export for Laser/Mill"),
                                    tr("There are no outlines on the chosen layers. Draw "
                                       "something, or import an SVG or DXF file."))
            self.hint.setText(tr("Nothing was exported."))
            return None
        if path is None:
            path, _ = QFileDialog.getSaveFileName(
                self, tr("Export for Laser/Mill"), self.export_name("." + ext),
                EXPORT_FILTERS[kind])
            if not path:
                return None
            if not os.path.splitext(path)[1]:
                path += "." + ext
        filled = [n for n in names
                  if drawing.layers.get(n) is not None and drawing.layers[n].op == "raster"]
        s_max = int(options.get("s_max") or GCODE_S_MAX_DEFAULT)
        dynamic = bool(options.get("dynamic", True))
        setup = rotary.setup_of(options) if kind == "gcode" else None
        vinyl_opts = {k: options[k] for k in ("offset", "swivel_angle", "overcut",
                                              "weed_margin", "weed_lines", "mirror")
                      if k in options}
        pen_opts = {}
        if kind == "pen":
            pen_opts = {k: options[k] for k in ("spacing", "angle") if k in options}
            pen_opts["format"] = str(options.get("format") or "hpgl")
            if pen_opts["format"] == "gcode":
                pen_opts.update({k: options[k] for k in ("up", "down", "feed", "dwell")
                                 if k in options})
            if options.get("hatch"):
                pen_opts["hatch_layers"] = names
        per_sheet = bool(options.get("per_sheet")) and bool(self.doc.sheet.sheet_w) \
            and bool(self.doc.sheet.sheet_h)
        files = []
        try:
            if per_sheet:
                n = max(1, int(self.doc.sheet.sheet_count or 1))
                for si in range(n):
                    sub = nesting.sheet_subdrawing(drawing, si)
                    target = self.sheet_file_name(path, si + 1, ext)
                    if options.get("per_layer"):
                        for nm in names:
                            one = self.layer_file_name(target, nm, ext)
                            self._write_vector(sub, one, kind, [nm],
                                               [nm] if nm in filled else [],
                                               s_max=s_max, dynamic=dynamic,
                                               setup=setup, vinyl_opts=vinyl_opts,
                                               pen_opts=pen_opts)
                            files.append(one)
                    else:
                        self._write_vector(sub, target, kind, names, filled,
                                           s_max=s_max, dynamic=dynamic, setup=setup,
                                           vinyl_opts=vinyl_opts, pen_opts=pen_opts)
                        files.append(target)
            elif options.get("per_layer"):
                for n in names:
                    one = self.layer_file_name(path, n, ext)
                    self._write_vector(drawing, one, kind, [n], [n] if n in filled else [],
                                       s_max=s_max, dynamic=dynamic, setup=setup,
                                       vinyl_opts=vinyl_opts, pen_opts=pen_opts)
                    files.append(one)
            else:
                self._write_vector(drawing, path, kind, names, filled,
                                   s_max=s_max, dynamic=dynamic, setup=setup,
                                   vinyl_opts=vinyl_opts, pen_opts=pen_opts)
                files.append(path)
        except Exception as e:
            QMessageBox.critical(self, tr("Export Failed"), str(e))
            return None
        where = (files[0] if len(files) == 1
                 else tr("{n} files ({first})").format(n=len(files), first=files[0]))
        n_paths = len(drawing.paths)
        seconds = (gcode_mill.mill_estimate(drawing, compensate=False)["seconds"]
                   if kind == "mill"
                   else job_estimate(drawing)["total"])
        if kind in ("gcode", "mill"):
            message = (trn("{n} outline exported to {where} with kerf/cutter compensation, "
                           "estimated time {time}",
                           "{n} outlines exported to {where} with kerf/cutter compensation, "
                           "estimated time {time}", n_paths) if options.get("compensate")
                       else trn("{n} outline exported to {where}, estimated time {time}",
                                "{n} outlines exported to {where}, estimated time {time}",
                                n_paths))
        else:
            message = (trn("{n} outline exported to {where} with kerf/cutter compensation",
                           "{n} outlines exported to {where} with kerf/cutter compensation",
                           n_paths) if options.get("compensate")
                       else trn("{n} outline exported to {where}",
                                "{n} outlines exported to {where}", n_paths))
        self.hint.setText(message.format(n=n_paths, where=where,
                                         time=(fmt_time(seconds)
                                               if kind in ("gcode", "mill") else None)))
        return files[0]

    def import_dropped_file(self, path):
        """A dropped file: a 3D model or a vector drawing."""
        if vector_import.is_vector(path) or is_mesh(path):
            self.import_file(path)

    def dragEnterEvent(self, e):
        md = e.mimeData()
        if md.hasUrls() and any(vector_import.is_vector(u.toLocalFile()) or
                                is_mesh(u.toLocalFile()) for u in md.urls()):
            e.acceptProposedAction()

    def dragMoveEvent(self, e):
        self.dragEnterEvent(e)

    def dropEvent(self, e):
        md = e.mimeData()
        if not md.hasUrls():
            return
        paths = [u.toLocalFile() for u in md.urls() if u.isLocalFile()]
        supported = [p for p in paths if vector_import.is_vector(p) or is_mesh(p)]
        if not supported:
            return
        e.acceptProposedAction()
        for p in supported:
            self.import_dropped_file(p)

    def last_dir(self, name=""):
        base = os.path.dirname(self.doc.path) if self.doc.path else (
            os.path.dirname(self.settings.recent[0]) if self.settings.recent else os.path.expanduser("~"))
        return os.path.join(base, name) if name else base

    def add_recent(self, path):
        r = [p for p in self.settings.recent if p != path]
        self.settings.recent = [path] + r
        self.settings.save()
        self.update_recent_menu()

    def update_recent_menu(self):
        self.recent_menu.clear()
        for p in self.settings.recent[:8]:
            a = self.recent_menu.addAction(os.path.basename(p))
            a.setToolTip(p)
            a.triggered.connect(lambda checked=False, p=p: self.file_open(p))
        self.recent_menu.setEnabled(bool(self.settings.recent))

    def export_objects(self):
        """Printable parts for export; refuses when something is not a closed volume."""
        only = bool(self.doc.selected_groups())
        return self._validated_parts(ops.parts(self.doc, only_selected=only))

    def _validated_parts(self, part_list):
        """The export warnings for an already computed part list; the list, or None to stop."""
        if not part_list:
            QMessageBox.information(self, tr("Export"), tr("There are no volumes to export. "
                                                           "Draw a face and use Push/Pull (P)."))
            return None
        bad = [p for p in part_list if p.problem]
        if bad:
            text = "\n".join(f"• {p.name}: {p.problem}" for p in bad)
            if not [p for p in part_list if p.manifold is not None]:
                self.ask_export(tr("Not a single part is a closed volume:\n\n{parts}").format(
                    parts=text))
                return None
            if not self.ask_export(tr("These parts are not closed and are skipped:\n\n{parts}"
                                      "\n\nExport anyway?").format(parts=text)):
                return None
        return part_list

    def ask_export(self, text):
        """The export warning, with a button that opens the Print Check panel."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle(tr("Export"))
        box.setText(text)
        b_open = box.addButton(tr("Open Print Check"), QMessageBox.ActionRole)
        b_no = box.addButton(QMessageBox.No)
        b_yes = box.addButton(QMessageBox.Yes)
        box.setDefaultButton(b_no)
        box.exec()
        clicked = box.clickedButton()
        if clicked is b_open:
            self.open_print_check()
            return False
        return clicked is b_yes

    def export_name(self, ext):
        base = os.path.splitext(self.doc.path)[0] if self.doc.path else os.path.join(self.last_dir(), "model")
        return base + ext

    def export_stl(self):
        self._export_parts_async("stl")

    def export_3mf(self):
        self._export_parts_async("3mf")

    def export_stl_colors(self):
        self._export_parts_async("colors")

    def export_obj(self):
        self._export_parts_async("obj")

    def export_step(self):
        self._export_parts_async("step")

    def mill3d_job(self):
        """CNC > 3D Mill Job… and File > Export: the solids of the model under the cutter.

        The selected parts when something is selected and the whole model otherwise, the
        same choice the STL export makes. A mill follows a surface, so without a solid
        there is nothing to follow: that is said in the status bar, and the dialog stays
        away. It is modeless, because the toolpaths are drawn over the model and one wants
        to walk around them while the dialog is still open.
        """
        if not (self.doc.selected_groups() or self.doc.visible_groups() or self.doc.root.F):
            self.hint.setText(tr("There is no solid in the model to mill."))
            self.setFocus()
            return None
        dlg = getattr(self, "_mill3d_dialog", None)
        if dlg is None:
            dlg = self._mill3d_dialog = Mill3DDialog(self)
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()
        return dlg

    def cam_workspace(self):
        """CNC > CAM Workspace…: the job of the mill - the stock, the cutters, the passes.

        Modeless like the 3D mill dialog, because the toolpaths are drawn over the model and
        one wants to walk around them while the window is still open. The job it works on is
        the one of the document (`doc.cam`), so it is saved with the model; an empty model is
        no reason to keep the window away, because a 2.5D operation mills the worksheet.
        """
        win = getattr(self, "_cam_workspace", None)
        if win is None:
            win = self._cam_workspace = CamWorkspace(self)
        win.show()
        win.raise_()
        win.activateWindow()
        return win

    def _export_parts_async(self, kind):
        """Export the printable parts in the background: prepare, ask, write.

        ``kind`` is "stl", "3mf", "obj", "step" or "colors". Turning the model into solids and
        writing the file run in the background so the window keeps responding; the
        warnings and the file-name dialog stay on the GUI thread, in the same order
        as a synchronous export. Only the preparation can be cancelled, and then no
        file is written; the write itself is atomic and runs to its end.
        """
        only = bool(self.doc.selected_groups())

        def prepare(report):
            report(0.0, tr("Preparing…"))
            return ops.parts(self.doc, only_selected=only)

        def prepared(part_list):
            part_list = self._validated_parts(part_list)
            if part_list is None:
                return
            if kind == "stl":
                path, _ = QFileDialog.getSaveFileName(self, tr("Export as STL"),
                                                      self.export_name(".stl"), "STL (*.stl)")
            elif kind == "3mf":
                path, _ = QFileDialog.getSaveFileName(self, tr("Export as 3MF"),
                                                      self.export_name(".3mf"), "3MF (*.3mf)")
            elif kind == "obj":
                path, _ = QFileDialog.getSaveFileName(self, tr("Export as OBJ"),
                                                      self.export_name(".obj"), "OBJ (*.obj)")
            elif kind == "step":
                path, _ = QFileDialog.getSaveFileName(self, tr("Export as STEP"),
                                                      self.export_name(".step"),
                                                      "STEP (*.step *.stp)")
            else:
                path, _ = QFileDialog.getSaveFileName(self, tr("STL per Color (base name)"),
                                                      self.export_name(".stl"), "STL (*.stl)")
            if path:
                self._write_export_async(kind, path, part_list)

        background.run(self, prepare, text=tr("Preparing…"),
                       on_done=prepared, on_error=self._export_failed)

    def _write_export_async(self, kind, path, part_list):
        """Write an already validated part list to `path` in the background."""
        materials = [list(m) for m in self.doc.materials]
        name = os.path.splitext(os.path.basename(path))[0]

        def write(report):
            report(0.0, tr("Exporting…"))
            if kind == "stl":
                return ("stl", fileio.export_stl(path, part_list))
            if kind == "3mf":
                return ("3mf", fileio.export_3mf(path, part_list, materials, name))
            if kind == "obj":
                # the .mtl holds one material per color of the parts that are written
                colors = len({fileio.obj_material(p.color)[0]
                              for p in part_list if p.manifold is not None})
                return ("obj", (fileio.export_obj(path, part_list), colors))
            if kind == "step":
                return ("step", fileio.export_step(path, part_list))
            return ("colors", fileio.export_stl_per_color(path, part_list, materials))

        def written(outcome):
            what, value = outcome
            if what == "stl":
                self.hint.setText(tr("STL exported ({n} triangles, watertight): {path}")
                                  .format(n=value, path=path))
            elif what == "obj":
                n, colors = value
                self.hint.setText(tr("OBJ exported ({n} triangles, {colors} colors): {path}")
                                  .format(n=n, colors=colors, path=path))
            elif what == "step":
                self.hint.setText(tr("STEP exported ({n} faces): {path}")
                                  .format(n=value, path=path))
            elif what == "3mf":
                lines = "\n".join(tr("  extruder {e}: {name}").format(e=e, name=n)
                                  for n, e in value)
                note = ""
                top = plates.plate_count(self.doc, self.settings.bed_size)
                if top > plates.FIRST:
                    # a 3MF has no word for a second bed: what is not on plate 1 keeps the place
                    # it has in the model, which is beside the bed of the slicer
                    note = "\n\n" + tr(
                        "This model stands on {n} plates, and a 3MF carries no plates: every part "
                        "keeps the place it has in Volura, so everything of the plates after the "
                        "first stands beside the bed of your slicer. Slice those plates here with "
                        "File > Slice all Plates…, or move them onto the bed first.").format(n=top)
                QMessageBox.information(self, tr("3MF Exported"),
                                        tr("{path}\n\nColors per filament:\n{lines}\n\n"
                                           "Open the file in PrusaSlicer, OrcaSlicer or Bambu Studio; "
                                           "every color is already on the right filament. The slicer "
                                           "shows its own filament colors: give its filaments these "
                                           "colors to see the model as in Volura.").format(
                                            path=path, lines=lines) + note)
            else:
                QMessageBox.information(self, tr("STL per Color"),
                                        tr("Written:\n{files}\n\nLoad them together in your slicer as "
                                           "one object with several parts.").format(
                                            files="\n".join(value)))

        background.run(self, write, text=tr("Exporting…"), can_cancel=False,
                       on_done=written, on_error=self._export_failed)

    def _export_failed(self, exc):
        QMessageBox.critical(self, tr("Exporting Failed"), str(exc))

    # ------------------------------------------------------------ 2D vector export
    def _export_vector_sync(self, kind, path, opts):
        """Compute, check and write the drawing now; returns the path, or None."""
        try:
            drawing = self.vector_export_drawing(opts)
        except Exception as e:
            QMessageBox.critical(self, tr("Export Failed"), str(e))
            return None
        if not drawing.paths:
            msg = self.vector_export_empty_message(opts, drawing)
            if drawing.warnings:
                msg += "\n\n" + "\n".join(drawing.warnings)
            QMessageBox.information(self, tr("Export 2D Vector"), msg)
            self.hint.setText(tr("Nothing was exported."))
            return None
        try:
            (dxf.write_dxf if kind == "dxf" else svg.write_svg)(drawing, path)
        except Exception as e:
            QMessageBox.critical(self, tr("Export Failed"), str(e))
            return None
        self.hint.setText(trn("{n} outline exported to {where}",
                              "{n} outlines exported to {where}", len(drawing.paths))
                          .format(n=len(drawing.paths), where=path))
        return path

    def _export_vector_async(self, kind, opts):
        """The interactive export: build the drawing in the background, then ask and write."""
        def compute(report):
            report(0.0, tr("Preparing…"))
            return self.vector_export_drawing(opts)

        def computed(drawing):
            if not drawing.paths:
                msg = self.vector_export_empty_message(opts, drawing)
                if drawing.warnings:
                    msg += "\n\n" + "\n".join(drawing.warnings)
                QMessageBox.information(self, tr("Export 2D Vector"), msg)
                self.hint.setText(tr("Nothing was exported."))
                return
            path, _ = QFileDialog.getSaveFileName(
                self, tr("Export 2D Vector"), self.export_name("." + kind),
                "SVG (*.svg)" if kind == "svg" else "DXF (*.dxf)")
            if not path:
                return
            if not os.path.splitext(path)[1]:
                path += "." + kind
            self._write_vector_async(drawing, path, kind)

        background.run(self, compute, text=tr("Preparing…"), on_done=computed,
                       on_error=self._vector_export_failed)
        return None

    def _vector_export_failed(self, exc):
        QMessageBox.critical(self, tr("Export Failed"), str(exc))

    # ------------------------------------------------------------ hide / lock
    def _paste_svg_from_clipboard(self):
        """Edit > Paste: import SVG from the clipboard (e.g. from Inkscape)."""
        md = QApplication.clipboard().mimeData()
        if md is None or not md.hasFormat("image/svg+xml"):
            return False
        raw = bytes(md.data("image/svg+xml"))
        try:
            drawing = vector_import.load_svg_text(raw.decode("utf-8", "replace"))
        except Exception as e:
            QMessageBox.critical(self, tr("Paste Failed"), str(e))
            return True
        self.import_vector_interactive(None, drawing=drawing, name=tr("Pasted SVG"))
        return True

    # ------------------------------------------------------------ solids
    def _sel_groups(self, minimum=1):
        groups = self.doc.selected_groups()
        if len(groups) < minimum:
            QMessageBox.information(self, "Volura",
                                    trn("Select at least {n} group. First make a group of loose "
                                        "geometry (G).",
                                        "Select at least {n} groups. First make a group of loose "
                                        "geometry (G).", minimum).format(n=minimum))
            return None
        return groups

    def _failed(self, e):
        """Undo the checkpoint of an operation that turned out to be impossible."""
        self.doc.undo()
        self.doc.redo_stack.clear()
        QMessageBox.warning(self, "Volura", str(e))

    def trim_solids(self):
        """Tools > Solid Tools > Trim: the second group minus the first."""
        groups = self._sel_groups(2)
        if not groups:
            return
        if len(groups) != 2:
            QMessageBox.information(self, "Volura", tr("Select exactly two groups: the second is "
                                                       "trimmed with the first."))
            return
        groups = self._in_selection_order(self.unlocked(groups))
        if len(groups) != 2:
            return
        self.doc.checkpoint()
        try:
            res = ops.trim(self.doc, groups[0], groups[1])
        except ValueError as e:
            self._failed(e)
            return
        keep = res or groups[0]
        self.doc.set_selection([("g", keep.id, keep.id)])
        self.doc.notify()

    # ------------------------------------------------------------ elephant foot chamfer

    def elephant_foot_chamfer(self):
        """Tools > Print Tools > Elephant Foot Chamfer: a small chamfer along the bottom
        edges of the selected groups, so the squashed first layer does not stick out."""
        gids = self._target_groups()
        if not gids:
            return
        size, ok = QInputDialog.getDouble(self, tr("Elephant Foot Chamfer"),
                                          tr("Chamfer of the bottom edges (mm):"),
                                          self.settings.elephant_foot_size, 0.1, 2.0, 2)
        if not ok:
            return
        self.settings.elephant_foot_size = float(size)
        self.settings.save()
        segments = int(self.settings.circle_segments)

        def work(report):
            # cutting the chamfer of every part is the slow part: seconds for a big model,
            # so it happens here and the window keeps responding
            out, skipped = [], 0
            for n, gid in enumerate(gids):
                report(n / len(gids), tr("Chamfering the bottom edges…"))
                g = self.doc.group(gid)
                new = ops.elephant_foot_chamfer(g, size, segments)
                if new is None:
                    skipped += 1
                else:
                    out.append((g, new))
            return out, skipped

        def done(result):
            out, skipped = result
            if not out:
                # nothing changed: no undo step either
                self.hint.setText(tr("None of these parts has bottom edges to chamfer."))
                return
            self.doc.checkpoint()         # one undo brings all the old shapes back
            for g, new in out:
                g.ents = new
            self.doc.notify()
            msg = trn("Chamfered the bottom edges of {n} part.",
                      "Chamfered the bottom edges of {n} parts.", len(out)).format(n=len(out))
            if skipped:
                msg += " " + trn("{n} part was skipped: no bottom edges, or the size is "
                                 "too large.",
                                 "{n} parts were skipped: no bottom edges, or the size is "
                                 "too large.", skipped).format(n=skipped)
            self.hint.setText(msg)

        def failed(exc):
            QMessageBox.warning(self, "Volura", str(exc))    # nothing changed, so no undo

        background.run(self, work, text=tr("Chamfering the bottom edges…"),
                       on_done=done, on_error=failed)

    # ------------------------------------------------------------ mouse ears

    def _run_mouse_ears(self, gids, diameter, height):
        """The background run of Mouse Ears, one undo step for all the parts together."""
        segments = int(self.settings.circle_segments)

        def work(report):
            # the boolean of every part is the slow part: seconds for a big model, so it
            # happens here and the window keeps responding
            out, skipped = [], 0
            for n, gid in enumerate(gids):
                report(n / len(gids), tr("Adding mouse ears…"))
                g = self.doc.group(gid)
                new = ops.mouse_ears_part(g, diameter, height, segments=segments)
                if new is None:
                    skipped += 1
                else:
                    out.append((g, new))
            return out, skipped

        def done(result):
            out, skipped = result
            if not out:
                # nothing changed: no undo step either
                self.hint.setText(tr("None of these parts has a sharp bottom corner."))
                return
            self.doc.checkpoint()         # one undo brings all the old shapes back
            for g, new in out:
                g.ents = new
            self.doc.notify()
            msg = trn("Added mouse ears to {n} part.",
                      "Added mouse ears to {n} parts.", len(out)).format(n=len(out))
            if skipped:
                msg += " " + trn("{n} part was skipped: no sharp bottom corners, or not a "
                                 "closed volume.",
                                 "{n} parts were skipped: no sharp bottom corners, or not a "
                                 "closed volume.", skipped).format(n=skipped)
            self.hint.setText(msg)

        def failed(exc):
            QMessageBox.warning(self, "Volura", str(exc))    # nothing changed, so no undo

        background.run(self, work, text=tr("Adding mouse ears…"),
                       on_done=done, on_error=failed)

    # ------------------------------------------------------------ lattice infill

    def _run_lattice(self, gids, cell, thickness, shell, open_bottom, manifolds=None):
        """The background run of Lattice Infill: every selected part becomes shell and
        lattice, one undo step for all of them together. `manifolds` ({group id: Manifold})
        are those the dialog already read for its estimate."""
        manifolds = dict(manifolds or {})

        def work(report):
            # the lattice of every part is the slow part: seconds for a big model, so it
            # happens here and the window keeps responding
            out, thin, bad = [], 0, 0
            for n, gid in enumerate(gids):
                report(n / len(gids), tr("Filling with a lattice…"))
                g = self.doc.group(gid)
                m = manifolds.get(gid)
                if m is None:
                    try:
                        m = ops.closed_manifold(g)
                    except ValueError:
                        bad += 1
                        continue
                res = lattice.lattice_part(m, cell, thickness, shell, open_bottom)
                if res.too_thin:
                    thin += 1
                else:
                    out.append((g, Entities.from_manifold(res.manifold)))
            return out, thin, bad

        def done(result):
            out, thin, bad = result
            if not out:
                # nothing changed: no undo step either
                self.hint.setText(tr("None of these parts could get a lattice: it is thinner "
                                     "than twice the shell, or not a closed volume."))
                return
            self.doc.checkpoint()         # one undo brings all the old shapes back
            for g, ents in out:
                g.ents = ents
            self.doc.notify()
            msg = trn("Filled {n} part with a lattice.",
                      "Filled {n} parts with a lattice.", len(out)).format(n=len(out))
            if thin:
                msg += " " + trn("{n} part is thinner than twice the shell and stayed solid.",
                                 "{n} parts are thinner than twice the shell and stayed solid.",
                                 thin).format(n=thin)
            if bad:
                msg += " " + trn("{n} part is not a closed volume.",
                                 "{n} parts are not closed volumes.", bad).format(n=bad)
            self.hint.setText(msg)

        def failed(exc):
            QMessageBox.warning(self, "Volura", str(exc))    # nothing changed, so no undo

        background.run(self, work, text=tr("Filling with a lattice…"),
                       on_done=done, on_error=failed)

    # ------------------------------------------------------------ orient for printing

    def orient_for_printing(self):
        """Tools > Print Tools > Orient for Printing: turn the selected groups so that each
        stands on the face that needs the least support, like the auto-orient of a slicer."""
        gids = self._target_groups()
        if not gids:
            return
        limit = float(self.settings.overhang_limit)

        def work(report):
            # looking for the best face of every part is the slow part: seconds for a big
            # model, so it happens here and the window keeps responding
            out, skipped = [], 0
            for n, gid in enumerate(gids):
                report(n / len(gids), tr("Looking for the best way to print…"))
                d = ops.orient_direction(self.doc.group(gid), limit)
                if d is None:
                    skipped += 1
                else:
                    out.append((gid, d))
            return out, skipped

        def done(result):
            out, skipped = result
            if not out:
                # nothing to turn and nothing to drop: no undo step either
                self.hint.setText(tr("None of these parts can be turned: locked or not a "
                                     "closed volume."))
                return
            # a part that already stands the right way round on the bed does not move, so
            # when no part moves there is nothing to undo and no checkpoint is taken
            moving = {gid for gid, d in out
                      if not ops.is_down(d) or abs(float(self.doc.group(gid).bbox()[0][2])) > 1e-6}
            if moving:
                self.doc.checkpoint()     # one undo brings all the old places back
            turned = unchanged = 0
            for gid, d in out:
                if gid in moving and ops.orient_group(self.doc, gid, d):
                    turned += 1
                else:
                    unchanged += 1
            self.doc.notify()
            msg = trn("Turned {n} part to need the least support.",
                      "Turned {n} parts to need the least support.", turned).format(n=turned)
            if unchanged:
                msg += " " + trn("{n} part was already the right way round.",
                                 "{n} parts were already the right way round.",
                                 unchanged).format(n=unchanged)
            if skipped:
                msg += " " + trn("{n} part was skipped: locked or not a closed volume.",
                                 "{n} parts were skipped: locked or not a closed volume.",
                                 skipped).format(n=skipped)
            self.hint.setText(msg)

        def failed(exc):
            QMessageBox.warning(self, "Volura", str(exc))    # nothing moved, so no undo

        background.run(self, work, text=tr("Orienting for printing…"),
                       on_done=done, on_error=failed)

    def _maybe_suggest_scale_up(self, groups):
        """After an import that came in tiny: ask whether the file was in other units and
        scale the new groups up around the origin, as one undo step of its own."""
        bb = ops.selection_bbox(self.doc, [("g", g.id, g.id) for g in groups])
        if bb is None:
            return
        size = float((bb[1] - bb[0]).max())
        if size >= ops.SMALL_IMPORT_MM:
            return
        factor = self._ask_scale_up(size)
        if not factor:
            return
        self.doc.checkpoint()
        ops.transform_selection(self.doc, np.eye(3) * factor, np.zeros(3),
                                items=[("g", g.id, g.id) for g in groups])
        self.doc.notify()
        self.view.zoom_extents()
        self.hint.setText(tr("Scaled up {factor}×: now {size} mm across").format(
            factor=f"{factor:g}", size=f"{size * factor:.1f}"))

    def _ask_scale_up(self, size):
        """The small-import question; the scale factor the user picked, or None."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Question)
        box.setWindowTitle(tr("Very Small Import"))
        box.setText(tr("This model is only {size} mm across, so its scale is probably wrong: "
                       "the file was likely made in other units than millimetres. Scale it "
                       "up?").format(size=f"{size:.2g}"))
        buttons = {}
        for unit, factor in ops.IMPORT_UNITS:
            label = tr("From {unit} (×{factor})").format(unit=tr(unit), factor=f"{factor:g}")
            buttons[box.addButton(label, QMessageBox.AcceptRole)] = factor
        box.addButton(tr("Keep size"), QMessageBox.RejectRole)
        box.exec()
        return buttons.get(box.clickedButton())

    def _maybe_suggest_simplify(self, g, n=None):
        """After a large import: ask whether to simplify the new group (or list of groups)
        right away. `n` is the triangle count when the caller already knows it (the import
        does)."""
        groups = [x for x in (g if isinstance(g, (list, tuple)) else [g]) if x is not None]
        if not groups or not self.settings.ask_simplify_import:
            return
        n = sum(ops.tri_count(x.ents) for x in groups) if n is None else n
        if n <= ops.LARGE_IMPORT_TRIANGLES:
            return
        if self._ask_simplify_import(n):
            self.simplify_groups(groups)

    def _ask_simplify_import(self, n):
        """The large-import question; True when the user wants to simplify now. The
        'Don't ask again' box turns the advice off in the settings (Preferences)."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Question)
        box.setWindowTitle(tr("Large Import"))
        box.setText(tr("This model has {n} triangles, which can make Volura slow. Simplify "
                       "it now? Recommended keeps the print quality (deviation under 0.02 "
                       "mm).").format(n=n))
        simplify_btn = box.addButton(tr("Simplify…"), QMessageBox.AcceptRole)
        box.addButton(tr("Not now"), QMessageBox.RejectRole)
        again = QCheckBox(tr("Don't ask again"))
        box.setCheckBox(again)
        box.exec()
        if again.isChecked():
            self.settings.ask_simplify_import = False
            self.settings.save()
        return box.clickedButton() is simplify_btn

    def intersect_faces(self, with_model):
        """Edit > Intersect Faces: the cut lines of the selection go into the model.

        "With Model" cuts with everything else in the model, "With Selection" only with
        the other selected items. The edges are added to the active context."""
        g = self.doc.group(self.doc.active) if self.doc.active != ROOT else None
        if g is not None and g.locked:
            self.warn_locked()
            return
        sel = [it for it in self.doc.selection if it[0] in ("f", "g")]
        if not sel:
            QMessageBox.information(self, "Volura", tr("First select the faces or groups whose "
                                                       "intersection lines you want."))
            return
        if with_model:
            items_a, items_b = sel, [it for it in ops.whole_items(self.doc) if it not in set(sel)]
        else:
            items_a = items_b = sel
        self.doc.checkpoint()
        new = ops.intersect_faces(self.doc, items_a, items_b)
        if not new:
            self.doc.undo()
            self.doc.redo_stack.clear()
            self.view.set_status(tr("No intersection lines found."))
            return
        self.doc.notify()

    def arrange_on_bed(self):
        """Tools > Arrange on Bed: lay the groups side by side on the bed, like a slicer."""
        items = [("g", gid, gid) for gid in self._target_groups()]
        if not items:
            return
        plate = self.arrange_plate(items)

        def work(report):
            # looking for a place for every part is the slow part: seconds for a pile of
            # parts, so it happens here and the window keeps responding
            report(0.1, tr("Arranging parts…"))
            return ops.arrange_placements(self.doc, items, self.settings.bed_size, plate=plate)

        def done(moves):
            # a part that already stands exactly where the nest puts it (no turn, no move,
            # already on the bed) does not change: it is no reason for an undo step
            real = [(gid, M3, t) for gid, M3, t in moves
                    if not np.allclose(M3, np.eye(3)) or not np.allclose(t, 0.0)
                    or abs(float(self.doc.group(gid).bbox()[0][2])) > 1e-6]
            if not real:
                return                        # nothing to move: no undo step either
            self.doc.checkpoint()             # one undo brings all the old places back
            for gid, M3, t in real:
                sel = [("g", gid, gid)]
                ops.transform_selection(self.doc, M3, t, items=sel)
                ops.drop_to_bed(self.doc, sel)
            self.doc.notify()
            self.hint.setText(trn("Arranged {n} part on the bed.",
                                  "Arranged {n} parts on the bed.", len(real))
                              .format(n=len(real)))

        def failed(exc):
            QMessageBox.warning(self, "Volura", str(exc))    # nothing moved, so no undo either

        background.run(self, work, text=tr("Arranging…"), on_done=done, on_error=failed)

    def arrange_plate(self, items) -> int:
        """The bed Arrange on Bed lays its parts out on: the one the given groups stand on.

        A project spread over several plates is arranged one plate at a time, so the parts of
        the plate you are looking at are nested together and the parts of the other plates stay
        where they are. With nothing to go by - empty groups, or none at all - the plate the
        Print tab shows wins."""
        for gid in [i for _k, _c, i in items]:
            g = self.doc.group(gid)
            if g is not None and g.bbox() is not None:
                return plates.plate_of_group(g, self.settings.bed_size)
        return self.current_plate()

    def arrange_on_plates(self):
        """Tools > Arrange on Plates: spread the groups over as many beds as they need.

        The same nesting as Arrange on Bed, but what does not fit on the first bed goes to the
        second and so on, each bed filled the same way. One undo step takes the whole spread
        back, and every part ends up standing on a bed of its own."""
        items = [("g", gid, gid) for gid in self._target_groups()]
        if not items:
            return

        def work(report):
            report(0.1, tr("Arranging parts…"))
            return ops.arrange_plate_placements(self.doc, items, self.settings.bed_size)

        def done(moves):
            # as in Arrange on Bed: a part that already stands where its plate puts it is no
            # reason for an undo step
            real = [one for one in moves
                    if not np.allclose(one[1], np.eye(3)) or not np.allclose(one[2], 0.0)
                    or abs(float(self.doc.group(one[0]).bbox()[0][2])) > 1e-6]
            if not real:
                return
            self.doc.checkpoint()             # one undo brings all the old places back
            used = set()
            for gid, M3, t, plate in real:
                sel = [("g", gid, gid)]
                ops.transform_selection(self.doc, M3, t, items=sel)
                ops.drop_to_bed(self.doc, sel)
                used.add(plate)
            self.doc.notify()
            self.hint.setText(trn("Arranged {n} part on {p} plate.",
                                  "Arranged {n} parts on {p} plates.", len(real))
                              .format(n=len(real), p=max(used, default=1)))

        def failed(exc):
            QMessageBox.warning(self, "Volura", str(exc))

        background.run(self, work, text=tr("Arranging…"), on_done=done, on_error=failed)

    def insert_primitive(self, kind):
        fields = {
            "box": [(tr("Width (X)"), 20), (tr("Depth (Y)"), 20), (tr("Height (Z)"), 20)],
            "cylinder": [(tr("Radius"), 10), (tr("Height"), 20)],
            "cone": [(tr("Bottom radius"), 10), (tr("Top radius"), 0), (tr("Height"), 20)],
            "sphere": [(tr("Radius"), 10)],
            "torus": [(tr("Major radius"), 15), (tr("Tube radius"), 4)],
        }[kind]
        dlg = QDialog(self)
        dlg.setWindowTitle(tr("Insert"))
        form = QFormLayout(dlg)
        spins = []
        for label, v in fields:
            sp = QDoubleSpinBox()
            sp.setRange(0 if label == tr("Top radius") else 0.01, 10000)
            sp.setDecimals(2)
            sp.setSuffix(" mm")
            sp.setValue(v)
            form.addRow(label, sp)
            spins.append(sp)
        seg = QSpinBox()
        seg.setRange(3, 512)
        seg.setValue(self.settings.circle_segments)
        if kind != "box":
            form.addRow(tr("Segments"), seg)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)
        if dlg.exec() != QDialog.Accepted:
            return
        vals = [s.value() for s in spins]
        if kind == "cone":
            vals = [vals[0], vals[1], vals[2]]
        try:
            m = ops.primitive(kind, *vals, segments=seg.value())
        except Exception as e:
            QMessageBox.critical(self, tr("Insert"), str(e))
            return
        bx, by, _ = self.settings.bed_size
        lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
        m = m.translate((bx / 2 - (lo[0] + hi[0]) / 2, by / 2 - (lo[1] + hi[1]) / 2, -lo[2]))
        names = {"box": tr("Box"), "cylinder": tr("Cylinder"), "cone": tr("Cone"),
                 "sphere": tr("Sphere"), "torus": tr("Torus")}
        self.doc.checkpoint()
        g = ops.group_from_manifold(self.doc, m, self.settings.current_color,
                                    f"{names[kind]} {self.doc.group_counter}")
        self.doc.group_counter += 1
        self.doc.active = ROOT
        self.doc.set_selection([("g", g.id, g.id)])
        self.doc.notify()
        self.set_tool("move")

    # ------------------------------------------------------------ updates
    def check_for_updates_on_startup(self):
        """Check quietly once a day; only in the standalone version, never in a test."""
        if is_offscreen() or not self.settings.check_updates or not getattr(sys, "frozen", False):
            return None
        q = qsettings()
        try:
            last = float(q.value(UPDATE_LAST_KEY, 0) or 0)
        except (TypeError, ValueError):
            last = 0.0
        if time.time() - last < UPDATE_INTERVAL:
            return None
        q.setValue(UPDATE_LAST_KEY, time.time())
        return self.check_for_updates(automatic=True)

    def check_for_updates(self, automatic=False):
        """Help > Check for Updates…: fetch the newest release from GitHub."""
        from . import updater       # network code: only here, not at startup
        if not automatic:
            self.hint.setText(tr("Looking for a newer version…"))
        def fetch(progress):
            release = updater.latest_release()
            try:
                from . import ai_models
                ai_models.detect()          # cached: the offer of the AI then costs nothing
            except Exception:  # noqa: BLE001 - the hardware check never stops an update
                pass
            return release

        self._update_bridge = run_in_background(
            fetch, lambda rel, err: self.on_update_result(rel, err, automatic))
        return self._update_bridge

    def on_update_result(self, release, error, automatic=False):
        from . import updater       # network code: only here, not at startup
        if error is not None or release is None:
            if not automatic:
                self.hint.setText("")
                detail = f"\n\n{error}" if error is not None else ""
                QMessageBox.information(self, tr("Updates"),
                                        tr("Volura could not reach GitHub or found no release.")
                                        + detail)
            return None
        if not updater.is_newer(release.version):
            if not automatic:
                self.hint.setText("")
                QMessageBox.information(self, tr("Updates"),
                                        tr("You have the newest version ({version}).").format(
                                            version=__version__))
            return None
        if automatic and qsettings().value(UPDATE_SKIP_KEY, "") == release.version:
            return None
        self.hint.setText(tr("Volura {version} is available.").format(version=release.version))
        return self.offer_update(release)

    def offer_update(self, release):
        """Ask whether the new version should go on now; the installer does the rest."""
        from . import updater       # network code: only here, not at startup
        box = QMessageBox(self)
        box.setWindowTitle(tr("New Version of Volura"))
        box.setIcon(QMessageBox.Information)
        box.setText(tr("<b>Volura {version}</b> is available. You now have {current}.").format(
            version=release.version, current=__version__))
        if release.notes.strip():
            box.setDetailedText(release.notes.strip())
        self_install = updater.can_self_install() and bool(release.setup_url)
        if self_install:
            box.setInformativeText(tr("Volura downloads the new version, closes, installs and "
                                      "then starts again. Your model is saved first if you "
                                      "want."))
            go = box.addButton(tr("Update Now"), QMessageBox.AcceptRole)
        else:
            box.setInformativeText(tr("Download the new version from the release page on GitHub."))
            go = box.addButton(tr("Open Download Page"), QMessageBox.AcceptRole)
        box.addButton(tr("Later"), QMessageBox.RejectRole)
        skip = box.addButton(tr("Skip This Version"), QMessageBox.DestructiveRole)
        ai = self.ai_update_offer() if self_install else None
        if ai is not None:
            box.setCheckBox(QCheckBox(tr("Also install the AI assistant: {label}, {size} "
                                         "({reason})").format(**ai)))
        box.exec()
        clicked = box.clickedButton()
        if clicked is skip:
            qsettings().setValue(UPDATE_SKIP_KEY, release.version)
        elif clicked is go:
            if ai is not None and box.checkBox() is not None and box.checkBox().isChecked():
                qsettings().setValue(AI_AFTER_UPDATE_KEY, ai["option"])
            if self_install:
                return self.install_update(release)
            QDesktopServices.openUrl(QUrl(release.page))
        return None

    def ai_update_offer(self):
        """What the update window may offer of the AI assistant: the option that suits this
        computer as {"option", "runtime", "label", "size", "reason"}, or None when one is
        installed already, the computer cannot run one or it is not published."""
        from . import ai_models
        try:
            if ai_models.read_choice(ai_models.choice_path()) is not None:
                return None             # installed: the new version keeps it up to date
            data = ai_models.load_manifest()
            rec = ai_models.recommend(ai_models.detect())
        except Exception:  # noqa: BLE001 - no offer is better than a broken update window
            return None
        if not rec or not ai_models.published(data, option=rec["option"],
                                              runtime=rec["runtime"]):
            return None
        entry = (data.get("options") or {}).get(rec["option"]) or {}
        size = ai_models.total_size(data, rec["option"], rec["runtime"])
        return dict(rec, label=str(entry.get("label") or rec["option"]),
                    size=ai_models.size_text(size))

    def update_ai_on_startup(self):
        """A while after the start: bring the AI assistant up to date with the models of
        this version, or install the one asked for with the update. Only in the standalone
        version with update checks on, never in a test."""
        if is_offscreen() or not self.settings.check_updates or not getattr(sys, "frozen",
                                                                            False):
            return None
        return self.update_ai_models()

    def update_ai_models(self, root=None):
        """Download, in the background, what the AI assistant needs: the newer files of the
        option that is installed (`ai_models.pending_update`), or the option the update
        window was asked to add. The status bar shows how far it is; a download that is
        stopped (by closing Volura) goes on at the next start."""
        from . import ai_models
        q = qsettings()
        wanted = str(q.value(AI_AFTER_UPDATE_KEY, "") or "")
        state = {"permille": 0, "label": ""}

        def task(report):
            data = ai_models.load_manifest()
            todo = ai_models.pending_update(root, data)
            fresh = False
            if todo is None and wanted and ai_models.read_choice(
                    ai_models.choice_path(root)) is None:
                runtime = ai_models.default_runtime(wanted)
                if runtime and ai_models.published(data, option=wanted, runtime=runtime):
                    todo, fresh = {"option": wanted, "runtime": runtime}, True
            if todo is None:
                return None
            entry = (data.get("options") or {}).get(todo["option"]) or {}
            state["label"] = str(entry.get("label") or todo["option"])
            total = ai_models.total_size(data, todo["option"], todo["runtime"])

            def progress(done, _total):
                state["permille"] = round(1000 * done / total) if total else 0
            ai_models.download(todo["option"], progress=progress, cancelled=report,
                               runtime=todo["runtime"], root=root, data=data)
            return {"label": state["label"], "fresh": fresh}

        timer = QTimer(self)
        timer.setInterval(1000)

        def tick():
            if state["label"]:
                self.hint.setText(tr("AI assistant: downloading {label}… {percent} %").format(
                    label=state["label"], percent=state["permille"] // 10))
        timer.timeout.connect(tick)
        timer.start()

        def done(result):
            timer.stop()
            q.remove(AI_AFTER_UPDATE_KEY)
            if result is None:
                return
            self.hint.setText((tr("AI assistant installed: {label}") if result["fresh"] else
                               tr("AI assistant updated: {label}")).format(
                                   label=result["label"]))

        def failed(exc):
            timer.stop()                # the key stays: the next start tries again
            self.hint.setText(tr("The AI assistant could not be updated: {error}").format(
                error=exc))

        def stopped():
            timer.stop()

        self._ai_update_job = background.run(
            self, task, text=tr("Updating the AI assistant…"), show_dialog=False,
            on_done=done, on_error=failed, on_cancel=stopped)
        return self._ai_update_job

    def install_update(self, release):
        """Save the model, download the installer and let it replace Volura."""
        from . import updater       # network code: only here, not at startup
        if not self.confirm_discard():
            return None
        dlg = QProgressDialog(tr("Downloading Volura {version}…").format(version=release.version),
                              tr("Cancel"), 0, 100, self)
        dlg.setWindowTitle(tr("Updating"))
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.setValue(0)
        stop = threading.Event()
        dlg.canceled.connect(stop.set)

        def progress(done, total):
            if total:
                dlg.setValue(min(99, int(100 * done / total)))

        def finished(path, error):
            dlg.reset()
            if error is not None:
                if not isinstance(error, InterruptedError):
                    QMessageBox.warning(self, tr("Updating"),
                                        tr("The download failed:\n{error}").format(error=error))
                return
            try:
                updater.run_installer(path)
            except OSError as e:
                QMessageBox.warning(self, tr("Updating"),
                                    tr("The installer could not start:\n{error}").format(error=e))
                return
            self.doc.dirty = False             # already saved or deliberately discarded
            self.close()

        self._update_bridge = run_in_background(
            lambda report: updater.download(release, report, stop.is_set), finished, progress)
        return dlg

    def about(self):
        QMessageBox.about(self, tr("About Volura"),
                          f"<h3>Volura {__version__}</h3>"
                          + tr("<p>Open source 3D modeling program for 3D printing, with the "
                               "workflow of SketchUp 2017.</p><p>On export every part is checked "
                               "for a closed volume and written flawlessly as STL or multicolor "
                               "3MF.</p>"
                               "<p>© 2026 L. van der Poel · License: MIT</p>"
                               "<p>Volura uses third-party open source software:</p><ul>"
                               "<li>Qt 6 and PySide6 (The Qt Company), LGPL v3. The Qt libraries "
                               "are separate files in the program folder and may be replaced; "
                               "source code at <a href='https://code.qt.io'>code.qt.io</a>.</li>"
                               "<li>Manifold (manifold3d), Apache 2.0</li>"
                               "<li>NumPy, BSD 3-clause</li>"
                               "<li>PyOpenGL, BSD-style</li>"
                               "<li>Python, PSF license</li>"
                               "<li>CuraEngine (UltiMaker), AGPL v3: a separate program for "
                               "File &gt; Slice; source code at <a href='https://github.com/"
                               "Ultimaker/CuraEngine'>github.com/Ultimaker/CuraEngine</a>. The "
                               "Cura printer profiles, LGPL v3</li>"
                               "<li>Printer profiles of OrcaSlicer, AGPL v3, as data</li>"
                               "<li>UVtools (command line), AGPL v3: a separate program for "
                               "File &gt; Slice for Resin, with its resin printer profiles</li></ul>"
                               "<p>The full license texts are in THIRD_PARTY_LICENSES.txt next to "
                               "the program.</p>")
                          + tr("<p><b>Sponsor Volura:</b> help us build more open source "
                               "software and keep releasing improvements. "
                               "<a href='{url}'>Become a sponsor</a></p>").format(url=SPONSOR_URL))

    def open_sponsor_page(self):
        """Help > Sponsor Volura…: open the GitHub Sponsors page in the browser."""
        QDesktopServices.openUrl(QUrl(SPONSOR_URL))

    # ------------------------------------------------------------ context menu
    def show_area_selection(self):
        total = sum(self.face_area(self.doc.ents(c), i) for c, i in self._selected_faces())
        QMessageBox.information(self, tr("Area"),
                                tr("Total area of the selection: {area:.2f} mm²").format(area=total))

    def show_area_material(self):
        ref = self._clicked_face()
        if ref is None:
            return
        c, fid = ref
        ents = self.doc.ents(c)
        color = ents.F[fid].color
        total = sum(self.face_area(ents, f) for f in ents.F if ents.F[f].color == color)
        QMessageBox.information(self, tr("Area"),
                                tr("Total area of this material: {area:.2f} mm²").format(area=total))

    def closeEvent(self, e):
        if not self.confirm_discard():
            e.ignore()
            return
        self.autosave_timer.stop()
        self.print_watch.stop()     # nothing asks the printers any more, and the icon goes too
        self.spacemouse.stop()
        for name in ("_laser_controller", "_cnc_controller"):
            controller = getattr(self, name, None)
            if controller is not None:
                controller.shutdown()     # let go of the cable; a job that runs is stopped
        workers.shutdown()          # stop the worker processes on the way out
        view = getattr(self, "view", None)
        if view is not None and view.isVisible():
            # the vertex buffers can only be given back while the context lives
            try:
                view.makeCurrent()
                view.release_gl()
            except Exception:
                pass        # a view that cannot be made current has nothing left to give back
        self.settings.save()
        remove_autosave()       # closed properly: there is nothing to restore
        e.accept()


def excepthook(exc_type, exc, tb):
    """An error outside the event handlers: the same log as there, plus a message."""
    text = errors.log_exception(exc_type, exc, tb, note="unhandled error")
    if is_offscreen():
        return
    app = QApplication.instance()
    if app is not None:
        QMessageBox.critical(None, tr("Volura - Unexpected Error"), text[-3000:])


def main(argv=None):
    argv = sys.argv if argv is None else argv
    if sys.platform.startswith("linux") and os.environ.get("WAYLAND_DISPLAY") \
            and not os.environ.get("QT_QPA_PLATFORM"):
        os.environ["QT_QPA_PLATFORM"] = "xcb"  # PyOpenGL needs GLX
    QApplication.setAttribute(Qt.AA_ShareOpenGLContexts)
    app = QApplication(argv)
    app.setApplicationName("Volura")
    app.setOrganizationName("Volura")
    app.setWindowIcon(icon("app"))
    theme.apply(str(qsettings().value("theme", theme.SYSTEM)), app)
    sys.excepthook = excepthook
    win = MainWindow()
    win.show()
    if len(argv) > 1 and os.path.exists(argv[1]):
        win.file_open(argv[1])
    return app.exec()
