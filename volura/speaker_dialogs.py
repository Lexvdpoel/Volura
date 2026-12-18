"""The "Speaker Cabinet…" dialog: the box a driver asks for and what it takes to build it.

The physics is not here: ``speaker_box`` works out the volume, the port and the curves from
the Thiele-Small data of a driver, and ``speaker_drivers`` keeps the data themselves. What
this module adds is the way a user asks for it: the driver he owns (one of the datasheets
Volura knows, or one he typed in himself), the kind of box he wants, and next to it what that
makes - the curves of the lumped model, the warnings about what does not fit, the cut list of
the panels - with two ways out: the panels on the worksheet, or the cabinet in the 3D model.

The curves are drawn with Qt's own painter: ``speaker_box.response`` gives the points and
``ResponseGraph`` plots them against the frequency, on a log axis like every loudspeaker
measurement, with the limit line that belongs to the curve. With every change of a field the
whole is computed again, but only after the hand has stopped moving: searching the alignment
of a big driver takes about half a second, which is exactly long enough to feel when it runs
on every keystroke.

What is chosen here comes back the next time under the settings that start with ``speaker_``;
the drivers the user added himself live as JSON under ``speaker_drivers``.
"""
from __future__ import annotations

import json
import json
import math
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRect, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import (QColor, QFont, QImage, QPainter, QPainterPath, QPalette, QPen,
                           QPolygonF)
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog,
                               QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget,
                               QListWidgetItem, QMessageBox, QPushButton, QScrollArea,
                               QSizePolicy, QSpinBox, QTabBar, QTableWidget, QTableWidgetItem,
                               QTabWidget, QVBoxLayout, QWidget)

from . import (background, cabinet_hardware, horn_flow_run as hfr, port_flow_run as pfr,
               port_flow_window,
               speaker_air as sa, speaker_array as sarr, speaker_bandpass as bp,
               speaker_bandpass_cab as bpc, speaker_box as sb, speaker_baffle, speaker_build,
               speaker_dsp as sdsp, speaker_horn as sh, speaker_hornload as shl, speaker_kit,
               speaker_measure as smeas, speaker_modes as sm, speaker_optimize,
               speaker_schematic, speaker_sketch, speaker_top as st, theme)
from .i18n import tr, trn
from .panels import note, swatch
from .settings import flag, qsettings
from .brand_combo import BRAND_ROLE, OWN_ROLE, SIZE_ROLE, BrandCombo
from .speaker_drivers import (SETTING_DRIVERS, SETTING_RADIATORS, Driver, PassiveRadiator,
                              computed_radiator_fs, derived_parameters, drivers_from_json,
                              drivers_to_json, find_driver, find_radiator, known_drivers,
                              known_radiators, radiator_problems, radiators_from_json,
                              radiators_to_json, validate)
from .speaker_refs import (MAX_REFERENCES, SETTING_REFS, Reference, from_json, reference_color,
                           to_json)
from .speaker_top import CompressionDriver

#: setting prefix of the choices of this dialog
SETTING = "speaker_"
#: the setting that keeps what was measured of the drivers of a two-way top
SETTING_MEASURED = SETTING + "measured"
#: ms between the last change of a field and the recomputation of the curves
REFRESH_DELAY_MS = 250
#: ms before the search for a place on the bed of the waveguide starts; that search is the
#: heaviest thing of the Top page and runs in the background, so it may wait a little longer
PIECES_DELAY_MS = 900
#: the height of the tab with the numbers of the cabinet: a top has the wiring diagram of its
#: crossover above the list of its parts, and that diagram carries numbers that have to be read
RESULT_TAB_H, DIAGRAM_TAB_H, ARRANGE_TAB_H = 240, 440, 320
#: the height of the Standing waves tab, which carries the pressure map of the note that is
#: selected under its table: two sections of a box need room to be read on
MODES_TAB_H = 460
#: the two ways out of the dialog
SHEET, MODEL = "sheet", "model"

#: the graphs, with the key of the curve in speaker_box.response and the unit of its axis
GRAPHS = (("spl", tr("Response"), tr("dB SPL")),
          ("max_spl", tr("Maximum SPL"), tr("dB SPL")),
          ("baffle_db", tr("Baffle"), tr("dB")),
          ("excursion_mm", tr("Excursion"), "mm"),
          ("force_n", tr("Cone force"), "N"),
          ("port_ms", tr("Port velocity"), "m/s"),
          ("phase_deg", tr("Phase"), "°"),
          ("delay_ms", tr("Group delay"), "ms"),
          ("impedance", tr("Impedance"), "Ω"),
          ("current_a", tr("Amplifier"), tr("W / VA")))

#: of these the curves a top has: the response of a top carries no curve of the cone or of the
#: port of its box, but how loud it gets and what it does to a transient are worth seeing over
#: the wide band a top plays
TOP_GRAPHS = ("spl", "max_spl", "baffle_db", "phase_deg", "delay_ms", "impedance")

#: of these the curves a horn has: the model of a horn knows the cone, the excursion and the
#: impedance of its driver, but not what an amplifier has to deliver for it, nor the force that
#: the excursion turns into
HORN_GRAPHS = ("spl", "max_spl", "excursion_mm", "port_ms", "phase_deg", "delay_ms",
               "impedance")

#: of these the curves a bandpass subwoofer has: its two chambers are worked out as a lumped
#: circuit, which knows the cone, the port and the impedance, but carries neither a maximum of
#: its own nor a phase or a group delay
BANDPASS_GRAPHS = ("spl", "excursion_mm", "port_ms", "impedance")

#: the graphs that show more than one curve: the key of the curve in the response, the word of
#: its legend, its colour, and whether it has an axis of its own at the right; the current of an
#: amplifier is two powers of ten below the watts that go with it and would be a flat line on the
#: axis of the watts, and the acceleration of a cone is not in newtons
GRAPH_CURVES = {"current_a": (("power_w", tr("Power (W)"), "#1565c0", False),
                              ("va", tr("Apparent power (VA)"), "#2e7d32", False),
                              ("current_a", tr("Current (A)"), "#c62828", True)),
                # the acceleration is the force over the moving mass: on an axis of its own it
                # would lie exactly under the force, so it is said in the note instead
                "force_n": (("force_n", tr("Force (N)"), "#1565c0", False),)}

#: how the panels are joined, in the words of the shop
JOINT_CHOICES = (("butt", tr("Butt joints (CNC router)")),
                 ("fingers", tr("Finger joints (laser)")))

#: how the printed waveguide is joined where it has to be cut to fit the bed; the identifiers
#: are those of ``joints.KINDS``, which stay Dutch, and the words are those of Print mode
PRINT_JOINTS = (("geen", tr("No joint (cut only)")),
                ("pennen", tr("Pins (on the upper part)")),
                ("losse pennen", tr("Holes for loose pins")),
                ("zwaluwstaart", tr("Dovetail")))

#: the shape of the cabinet: the golden ratio, or two sizes the user holds
SHAPES = (("golden", tr("Golden ratio")),
          ("lock", tr("Width and height are fixed")))

#: what a driver of the user is for
DRIVER_KINDS = (("sub", tr("Subwoofer")), ("woofer", tr("Midrange / woofer")))

#: where the mouth of a slot port is built
PORT_SIDES = (("bottom", tr("along the bottom")), ("side", tr("along the side")))

#: the extra cabinet types of the bass horn, with the kind of horn they stand for
HORN_BOXES = {"front_horn": "front", "tapped_horn": "tapped"}

#: the cabinet type of a two-way top: a woofer in its box with a horn driver on a waveguide
TOP_BOX = "top"
#: the cabinet type of a horn-loaded top: a midbass on a straight horn, horn driver on top
HORN_TOP_BOX = "hl_top"
#: the cabinet type of a bandpass subwoofer: the cone between two chambers, each with a port
BANDPASS_BOX = "bandpass"

#: the three bandpass alignments, as the dialog names them; the identifiers are those of
#: ``speaker_bandpass.KINDS`` and stay as they are
BANDPASS_KINDS = (("4th", tr("4th order")), ("6th", tr("6th order")),
                  ("horn", tr("With horn mouth")))


def is_horn(kind) -> bool:
    """Is this cabinet type one of the two bass horns?"""
    return str(kind) in HORN_BOXES


def is_top(kind) -> bool:
    """Is this cabinet type the two-way top?"""
    return str(kind) == TOP_BOX


def is_horn_top(kind) -> bool:
    """Is this cabinet type the horn-loaded top?"""
    return str(kind) == HORN_TOP_BOX


def is_bandpass(kind) -> bool:
    """Is this cabinet type the bandpass subwoofer?"""
    return str(kind) == BANDPASS_BOX


#: the words of the three bandpass alignments, as the summary and the Compare page show them
BANDPASS_LABELS = dict(BANDPASS_KINDS)


#: the choices of the cabinet type combo: the two boxes of part 1, the two horns, the two tops
#: and the bandpass subwoofer
BOX_CHOICES = (tuple((key, str(sb.BOX_LABELS[key])) for key in sb.BOX_TYPES)
               + tuple((box, tr("{h} horn").format(h=str(sh.HORN_LABELS[kind])))
                       for box, kind in HORN_BOXES.items())
               + ((TOP_BOX, tr("Top (two-way)")),)
               + ((HORN_TOP_BOX, tr("Top (horn-loaded)")),)
               + ((BANDPASS_BOX, tr("Bandpass")),))

#: the number boxes: field, default, lowest, highest and the step of the wheel
FIELDS = {"count": (1, 1, 4, 1),
          "qtc": (0.707, 0.2, 4.0, 0.05),
          "vb": (0.0, 0.0, 2000.0, 1.0),
          "fb": (0.0, 0.0, 200.0, 1.0),
          "thickness": (sb.THICKNESS, sb.THICKNESS_MIN, sb.THICKNESS_MAX, 0.5),
          "lock_width": (0.0, 0.0, 3000.0, 10.0),
          "lock_height": (0.0, 0.0, 3000.0, 10.0),
          "extra": (0.0, 0.0, sb.BRACE_MAX, 5.0),
          "terminal": (70.0, 0.0, 400.0, 5.0),
          "power": (0.0, 0.0, 5000.0, 50.0),
          "hipass": (0.0, 0.0, 200.0, 5.0),
          "lowpass": (sb.LOWPASS_DEFAULT, 0.0, sb.LOWPASS_MAX, 5.0),
          "port_count": (1, 1, 4, 1),
          "port_area": (0.0, 0.0, 200000.0, 100.0),
          "pr_sd_cm2": (0.0, 0.0, 50000.0, 10.0),
          "pr_mms": (0.0, 0.0, 5000.0, 5.0),
          "pr_vas": (0.0, 0.0, 2000.0, 5.0),
          "pr_qms": (sb.PR_QMS_DEFAULT, 0.2, 50.0, 0.5),
          "pr_xmax": (0.0, 0.0, 100.0, 0.5),
          "pr_count": (1, 1, sb.PR_COUNT_MAX, 1),
          "pr_added": (0.0, 0.0, 5000.0, 5.0),
          "fc": (sh.FC_DEFAULT, sh.FC_MIN, sh.FC_MAX, 1.0),
          "size": (sh.MOUTH_SIZE, sh.MOUTH_SIZE_MIN, sh.MOUTH_SIZE_MAX, 5.0),
          "compression": (sh.COMPRESSION, sh.COMPRESSION_MIN, sh.COMPRESSION_MAX, 0.1),
          "tap": (0.0, 0.0, sh.TAP_MAX, 0.05),
          "st_cm2": (0.0, 0.0, 50000.0, 10.0),
          "sm_cm2": (0.0, 0.0, 500000.0, 100.0),
          "length": (0.0, 0.0, sh.LENGTH_MAX, 50.0),
          "vrc": (0.0, 0.0, 2000.0, 1.0),
          "vtc": (0.0, 0.0, 2000.0, 1.0),
          "horn_width": (0.0, 0.0, 3000.0, 10.0),
          "horn_depth": (0.0, 0.0, 3000.0, 10.0),
          "horn_height": (0.0, 0.0, 3000.0, 10.0),
          "th_h": (st.TH_H, st.TH_H_MIN, st.TH_H_MAX, 1.0),
          "th_v": (st.TH_V, st.TH_V_MIN, st.TH_V_MAX, 1.0),
          "f_ctrl": (0.0, 0.0, st.FREQ_TOP, 10.0),
          "wg_length": (0.0, 0.0, st.LENGTH_MAX, 5.0),
          "wg_roll": (st.WG_ROLL_DEFAULT, st.WG_ROLL_MIN, st.WG_ROLL_MAX, 1.0),
          "fx": (0.0, 0.0, st.FX_MAX, 10.0),
          "pad": (0.0, 0.0, st.PAD_MAX, 0.5),
          # the parts of the crossover of the shop: the wire a coil is wound in and the peak the
          # music puts over the average, which is what a capacitor is rated for
          "wire": (st.WIRE_DEFAULT, st.WIRE_MIN, st.WIRE_MAX, 0.05),
          "crest": (st.CREST_DEFAULT, st.CREST_MIN, st.CREST_MAX, 0.5),
          "cd_offset": (0.0, 0.0, st.OFFSET_MAX, 5.0),
          # the horn of the midbass of a horn-loaded top: its own ranges, a midbass horn is
          # shorter than a bass horn and its chambers are smaller
          "hl_fc": (shl.FC_DEFAULT, shl.FC_MIN, shl.FC_MAX, 1.0),
          "hl_compression": (shl.COMPRESSION, shl.COMPRESSION_MIN, shl.COMPRESSION_MAX, 0.1),
          "hl_length": (shl.LENGTH_DEFAULT, 0.0, shl.LENGTH_MAX, 10.0),
          "hl_vtc": (0.0, 0.0, 500.0, 0.5),
          "hl_vrc": (0.0, 0.0, 500.0, 0.5),
          # the two chambers of a bandpass subwoofer and their ports; 0 in a volume, a tuning or
          # an area is the value the rules of `speaker_bandpass` fill in from the driver
          "bp_vr": (0.0, 0.0, 600.0, 1.0),
          "bp_vf": (0.0, 0.0, 300.0, 0.5),
          "bp_fb": (0.0, 0.0, 200.0, 0.5),
          "bp_fr": (0.0, 0.0, 200.0, 0.5),
          "bp_af": (0.0, 0.0, 200000.0, 100.0),
          "bp_ar": (0.0, 0.0, 200000.0, 100.0),
          "bp_length": (0.0, 0.0, 2000.0, 10.0),
          "bp_mouth": (0.0, 0.0, 500000.0, 100.0),
          "bed_w": (st.BED_DEFAULT[0], 10.0, 4000.0, 5.0),
          "bed_d": (st.BED_DEFAULT[1], 10.0, 4000.0, 5.0),
          "bed_h": (st.BED_DEFAULT[2], 10.0, 4000.0, 5.0),
          "edge_r": (18.0, 3.0, 40.0, 1.0),
          "recess": (0.0, 0.0, sb.RECESS_MAX, 1.0),
          "air_temp": (sa.DEFAULT.temp_c, -20.0, 50.0, 1.0),
          "air_hum": (sa.DEFAULT.humidity, 0.0, 100.0, 5.0),
          "air_press": (sa.DEFAULT.pressure_hpa, 500.0, 1100.0, 5.0),
          "added_mass": (0.0, 0.0, 500.0, 1.0),
          "distance_m": (sb.R_MIC, 0.1, sb.DISTANCE_MAX, 0.5),
          # the floor of the room: 0 in the height of the driver means the height the cabinet of
          # the fields gives it, standing on the floor with its front down
          "floor_source": (0.0, 0.0, 3.0, 0.05),
          "floor_ear": (1.0, 0.05, 3.0, 0.05),
          "floor_absorb": (3.0, 0.0, 20.0, 0.5),
          "cable_len": (0.0, 0.0, 50.0, 0.5),
          "cable_mm2": (sb.CABLE_MM2, 0.5, 16.0, 0.5),
          # the arrangement of several subs: how many boxes, the spacing between them in
          # millimetres - 0 is the spacing of the arrangement itself - and the frequency it is
          # aimed at; `speaker_array` works out the delay, the polarity and the gain of every box
          "arr_n": (2, 1, sarr.MAX_BOXES, 1),
          "arr_spacing": (0.0, 0.0, 5000.0, 10.0),
          "arr_target": (63.0, sarr.BAND_LO, sarr.BAND_HI, 1.0)}

#: the combo boxes: field, default and the table to choose from
CHOICES = {"wiring": ("parallel", (("parallel", tr("parallel")), ("series", tr("in series")))),
           "isobaric": ("off", tuple((key, str(sb.ISOBARIC_LABELS[key]))
                                     for key in sb.ISOBARIC_KINDS)),
           "kind": ("sub", tuple((key, str(info["label"])) for key, info in sb.KINDS.items())),
           "box": ("vented", BOX_CHOICES),
           "alignment": ("flat", tuple((key, str(sb.ALIGNMENT_LABELS[key]))
                                       for key in sb.ALIGNMENTS)),
           # the midbass horn of a horn-loaded top has alignments of its own
           "hl_alignment": ("automatic", tuple((key, str(shl.ALIGN_LABELS[key]))
                                               for key in shl.ALIGNS)),
           # the alignment of a bandpass subwoofer: a sealed or a vented rear chamber, or a
           # horn mouth instead of the front port
           "bp_kind": ("4th", BANDPASS_KINDS),
           # and whether its chambers are the ones the fields say or the flattest band Volura
           # can find over what they left at 0
           "bp_alignment": ("automatic", (("automatic", tr("Automatic")),
                                          ("manual", tr("Manual")))),
           "joints": ("butt", JOINT_CHOICES),
           "material": ("birch", tuple((key, str(sb.MATERIAL_LABELS[key]))
                                       for key in sb.MATERIALS)),
           "shape": ("golden", SHAPES),
           "port_kind": ("slot", tuple((key, str(info["label"]))
                                       for key, info in sb.PORT_KINDS.items())),
           "port_side": ("bottom", PORT_SIDES),
           # the panel the radiators are built in, as the model names its walls
           "pr_side": ("front", tuple((key, str(label))
                                      for key, label in sb.PR_SIDE_LABELS.items())),
           "flare": ("exponential", tuple((key, str(sh.FLARE_LABELS[key]))
                                          for key in sh.FLARES)),
           # the flare of the midbass horn of a horn-loaded top, chosen apart from the bass horn
           "hl_flare": ("exponential", tuple((key, str(sh.FLARE_LABELS[key]))
                                             for key in sh.FLARES)),
           "space": ("half", tuple((key, str(info["label"]))
                                   for key, info in sh.SPACES.items())),
           # where a cabinet of part 1 stands: the floor gives it a half space, free air does not,
           # and free standing lets the edges of its own front do the work of the step
           "cabinet_space": ("floor", tuple((key, str(sb.SPACE_LABELS[key]))
                                            for key in sb.SPACES)),
           # the woofer box of a two-way top stays sealed or vented: the fields of a radiator
           # are those of the cabinet page, and a top has no page of its own for them yet
           "top_box": ("vented", tuple((key, str(sb.BOX_LABELS[key]))
                                       for key in sb.BOX_TYPES if key != "passive")),
           "edge": ("square", tuple((key, str(st.EDGE_LABELS[key])) for key in st.EDGES)),
           "order": ("LR4", tuple((key, str(st.ORDER_LABELS[key])) for key in st.ORDERS)),
           # what a coil is wound on and what kind of capacitor hangs in the ladder
           "core": ("air", tuple((key, str(st.CORE_LABELS[key])) for key in st.CORES)),
           "cap_type": ("film", tuple((key, str(st.CAP_LABELS[key])) for key in st.CAP_TYPES)),
           "wg_joint": ("pennen", PRINT_JOINTS),
           # how the subs of a stack stand; `speaker_array` works out what that does in front of
           # them and behind
           "arr_layout": ("cardioid", tuple((key, str(sarr.LAYOUT_LABELS[key]))
                                            for key in sarr.LAYOUTS)),
           # the boards the Costs page lays the panels out on
           "kit_sheet": ("2440x1220", tuple((key, f"{w} x {h} mm")
                                            for key, (w, h) in speaker_kit.SHEETS.items()))}

#: the check boxes, with the state they start in
FLAGS = {"printed_port": True, "free_space": False, "filters": True, "zobel": True,
         "bsc": False, "lossy": False, "hot_coil": False,
         # the floor of the room comes on the graph and is never built into the response
         "floor_bounce": False}

#: the fields of speaker_box.Design this dialog asks for
OPTION_FIELDS = ("count", "wiring", "isobaric", "kind", "box", "alignment", "qtc", "vb", "fb",
                 "port_kind", "port_count", "port_area", "port_side", "printed_port",
                 "pr_mms", "pr_vas", "pr_qms", "pr_xmax", "pr_count", "pr_added",
                 "thickness", "material", "joints", "shape", "lock_width", "lock_height",
                 "extra", "power", "filters", "hipass", "lowpass", "terminal",
                 "recess", "hot_coil")

#: the fields of speaker_horn.Design the horn page asks for, beside the shared ones; the areas
#: and the sizes come from the dialog as cm2 and as outer millimetres and are turned over below
HORN_OPTION_FIELDS = ("count", "wiring", "power", "filters", "hipass", "lowpass", "thickness",
                      "joints", "terminal", "fc", "size", "flare", "compression", "st", "sm",
                      "length", "tap", "vtc", "vrc", "space", "width", "depth", "height")

#: the boxes of the pages, in the order in which they are remembered
NUMBER_BOXES = ("count", "qtc", "vb", "fb", "thickness", "lock_width", "lock_height", "extra",
                "terminal", "power", "hipass", "lowpass", "port_count", "port_area",
                "pr_sd_cm2", "pr_mms", "pr_vas", "pr_qms", "pr_xmax", "pr_count", "pr_added",
                "fc", "size", "compression", "tap", "st_cm2", "sm_cm2", "length", "vrc", "vtc",
                "horn_width", "horn_depth", "horn_height",
                "th_h", "th_v", "f_ctrl", "wg_length", "wg_roll", "fx", "pad", "cd_offset",
                "wire", "crest",
                "hl_fc", "hl_compression", "hl_length", "hl_vtc", "hl_vrc",
                "bp_vr", "bp_vf", "bp_fb", "bp_fr", "bp_af", "bp_ar", "bp_length", "bp_mouth",
                "bed_w", "bed_d", "bed_h", "edge_r", "recess",
                "air_temp", "air_hum", "air_press", "added_mass", "distance_m", "cable_len",
                "cable_mm2", "arr_n", "arr_spacing", "arr_target")
CHOICE_BOXES = ("wiring", "isobaric", "kind", "box", "alignment", "hl_alignment", "bp_kind",
                "bp_alignment", "joints", "material", "shape", "port_kind", "port_side",
                "pr_side", "flare", "hl_flare", "space", "cabinet_space", "top_box", "order",
                "wg_joint", "edge", "core", "cap_type", "arr_layout", "kit_sheet")


#: the blocks of the chain, in the words of the page; the kinds themselves are those of
#: ``speaker_dsp``
DSP_LABELS = {"peq": tr("Peaking EQ"), "gain": tr("Gain"),
              "highpass": tr("High-pass"), "lowpass": tr("Low-pass"),
              "highshelf": tr("High shelf"), "lowshelf": tr("Low shelf"),
              "notch": tr("Notch"), "allpass": tr("All-pass"),
              "lt": tr("Linkwitz transform"), "delay": tr("Delay"),
              "polarity": tr("Polarity")}

#: the fields every kind of block uses, and the word for every field: a polarity flip needs no
#: number at all and a filter needs the family and the order it is wound in
DSP_FIELDS = {"peq": ("f", "gain", "q"), "gain": ("gain",),
              "highpass": ("f", "type", "order"), "lowpass": ("f", "type", "order"),
              "highshelf": ("f", "gain", "q"), "lowshelf": ("f", "gain", "q"),
              "notch": ("f", "q"), "allpass": ("f", "q"),
              "lt": ("f0", "q0", "f", "q"), "delay": ("ms",), "polarity": ()}

#: every field the page has a widget for, in the order in which they come
DSP_FIELD_ORDER = ("f", "f0", "gain", "q", "q0", "ms", "type", "order")
DSP_FIELD_LABELS = {"f": tr("Frequency"), "f0": tr("Box frequency"), "gain": tr("Level"),
                    "q": tr("Q"), "q0": tr("Box Q"), "ms": tr("Time"), "type": tr("Type"),
                    "order": tr("Order")}

#: the number boxes of the page: default, lowest, highest, decimals, suffix
DSP_SPINS = {"f": (100.0, 10.0, 20000.0, 1, " Hz"),
             "f0": (60.0, 5.0, 20000.0, 1, " Hz"),
             "gain": (0.0, -60.0, 60.0, 1, " dB"),
             "q": (sdsp.PEQ_Q, 0.1, 30.0, 3, ""),
             "q0": (1.0, 0.1, 30.0, 3, ""),
             "ms": (0.0, 0.0, 1000.0, 2, " ms")}

#: the block a kind starts with, before the hand has changed anything: the Q of a shelf and of
#: the target of a transform is the flat one and that of a peaking filter the one of the
#: cookbook, and a transform starts on a box of 60 Hz that is meant to come down flat at 35 Hz
DSP_BLOCKS = {"peq": {"f": 100.0, "gain": 0.0, "q": sdsp.PEQ_Q},
              "gain": {"gain": 0.0},
              "highpass": {"f": 200.0, "type": "butter", "order": 4},
              "lowpass": {"f": 200.0, "type": "butter", "order": 4},
              "highshelf": {"f": 2000.0, "gain": 0.0, "q": sdsp.FLAT_Q},
              "lowshelf": {"f": 60.0, "gain": 0.0, "q": sdsp.FLAT_Q},
              "notch": {"f": 100.0, "q": sdsp.PEQ_Q},
              "allpass": {"f": 100.0, "q": sdsp.FLAT_Q},
              "lt": {"f0": 60.0, "q0": 1.0, "f": 35.0, "q": sdsp.FLAT_Q},
              "delay": {"ms": 0.0},
              "polarity": {}}

#: the families of a high- or low-pass block, in the words of the combo
DSP_TYPES = {"butter": tr("Butterworth"), "lr": tr("Linkwitz-Riley"),
             "bessel": tr("Bessel"), "q": tr("Q of your own")}

#: the three ways out of the page, in the words of their tooltips
DSP_EXPORTS = {"generic": tr("a plain list of biquads"),
               "minidsp": tr("a file for a miniDSP"),
               "apo": tr("a configuration for Equalizer APO")}

#: the word on the three buttons of the page
DSP_EXPORT_NAMES = {"generic": tr("Biquad list"), "minidsp": tr("miniDSP"),
                    "apo": tr("Equalizer APO")}

#: how much above what the chain does at 1 kHz a boost has to come to be worth a warning
DSP_BOOST_DB = 3.0

#: what a block that lifts the level is called in that sentence; a gain block has no frequency
#: of its own, so it is the chain as a whole that lifts
DSP_BOOST_WORDS = {"peq": tr("the peaking filter at {f} Hz"),
                   "gain": tr("the gain of the chain"),
                   "highshelf": tr("the high shelf at {f} Hz"),
                   "lowshelf": tr("the low shelf at {f} Hz"),
                   "lt": tr("the Linkwitz transform at {f} Hz")}


def dsp_chain(options: dict) -> tuple:
    """The blocks of an options dict that really do something: the ones that are switched on
    and that ``speaker_dsp`` can work out.

    The page only ever hands out blocks of the first kind, but a project file of somebody else
    can miss a frequency or carry a word where a number belongs, and a cabinet may not fall
    over on that. A block that is switched off keeps everything it holds and stays out here.
    """
    out = []
    for block in (options or {}).get("dsp") or ():
        if isinstance(block, dict) and block.get("enabled", True) and sdsp.usable(block):
            out.append(dict(block))
    return tuple(out)


def dsp_blocks(text: str) -> list:
    """The chain as the setting keeps it: JSON of the block dicts.

    Somebody who edits that file by hand gets a page without the blocks that make no sense - no
    JSON at all, no list, a block that is no dict, a kind Volura does not know - and never a
    dialog that cannot start. A block of a kind that is known gets the numbers it does not name,
    so that what stands in the fields is what the design works with.
    """
    try:
        data = json.loads(str(text or ""))
    except (TypeError, ValueError):
        return []
    out = []
    for block in data if isinstance(data, list) else []:
        kind = str(block.get("kind", "")) if isinstance(block, dict) else ""
        if kind not in sdsp.BLOCK_KINDS:
            continue
        filled = dict(DSP_BLOCKS.get(kind, {}))
        filled.update({key: block[key] for key in DSP_FIELD_ORDER if key in block})
        filled["kind"] = kind
        filled["enabled"] = bool(block.get("enabled", True))
        out.append(filled)
    return out


def sealed_pair(design) -> tuple | None:
    """The resonance and the Q of a sealed box: the pole pair its air spring makes, which is
    exactly what a Linkwitz transform divides out of the cabinet again.

    None for everything that is not a sealed box of its own: a vented box owes its pair to the
    port, a horn and a top to their own air.
    """
    if not isinstance(design, sb.Design) or design.box != "sealed" or not design.vb > 0.0:
        return None
    f0 = sb.box_resonance(design)
    g = sb.group(design)
    return f0, float(g["qts"]) * f0 / float(g["fs"])


def boost_block(chain) -> dict | None:
    """The block of a chain that lifts the level the most, or None when the chain only cuts.

    The block and its own numbers are what is worth naming in a warning: the chain as a whole
    says what happens, the block says who does it.
    """
    up = [block for block in chain
          if str(block.get("kind", "")) in DSP_BOOST_WORDS
          and float(block.get("gain", 0.0)) > DSP_BOOST_DB]
    return max(up, key=lambda block: float(block.get("gain", 0.0))) if up else None


def block_text(block: dict) -> str:
    """The line of one block in the list: the word for its kind and the numbers it stands on."""
    kind = str(block.get("kind", ""))
    bits = [DSP_LABELS.get(kind, kind)]
    for name in DSP_FIELDS.get(kind, ()):
        value = block.get(name)
        if name == "type":
            bits.append(str(DSP_TYPES.get(str(value), value)))
        elif isinstance(value, (int, float)):
            bits.append(f"{float(value):g}")
    return "  ".join(bits)



def defaults() -> dict:
    """What the dialog starts with: a sub in a vented box with a slot port."""
    out = {key: value[0] for key, value in FIELDS.items()}
    for key, (value, _table) in CHOICES.items():
        out[key] = value
    out.update(FLAGS)
    out["driver"] = default_driver().name
    out["cd"] = st.default_cd().name
    out["pr_radiator"] = ""
    return out


def default_driver() -> Driver:
    """The driver the dialog falls back on: the first subwoofer Volura knows."""
    drivers = [d for d in known_drivers() if d.kind == "sub"]
    return (drivers or known_drivers() or [Driver()])[0]


def user_drivers() -> list[Driver]:
    """The drivers the user added himself, as the setting keeps them."""
    return drivers_from_json(str(qsettings().value(SETTING_DRIVERS, "") or ""))


def save_user_drivers(drivers: list[Driver]):
    """Keep the drivers of the user; an empty list is no list at all."""
    qsettings().setValue(SETTING_DRIVERS, drivers_to_json(list(drivers or [])))
    qsettings().sync()


def all_drivers() -> list[Driver]:
    """Every driver to choose from: the datasheets first, then the ones the user added."""
    return known_drivers() + user_drivers()


def driver_named(name: str) -> Driver:
    """The chosen driver by name; the default one when the name remembers nothing."""
    return find_driver(str(name or ""), extra=user_drivers()) or default_driver()


#: the colours of the three patterns of the Arrangement page, one per frequency of
#: `speaker_array.POLAR_FREQS`, drawn over each other in the same circle
ARRANGE_COLOURS = ("#8d6e63", "#1565c0", "#00897b")

#: the choice of the radiator list that asks for a hole as big as the driver of the box
PR_FROM_DRIVER = "@driver"


def user_radiators() -> list[PassiveRadiator]:
    """The radiators the user added himself, as the setting keeps them."""
    return radiators_from_json(str(qsettings().value(SETTING_RADIATORS, "") or ""))


def save_user_radiators(radiators: list[PassiveRadiator]):
    """Keep the radiators of the user; an empty list is no list at all."""
    qsettings().setValue(SETTING_RADIATORS, radiators_to_json(list(radiators or [])))
    qsettings().sync()


def all_radiators() -> list[PassiveRadiator]:
    """Every radiator to choose from: the built-in ones first, then the ones the user added."""
    return known_radiators() + user_radiators()


def radiator_named(name) -> PassiveRadiator | None:
    """The radiator of a choice; None for no radiator and for the hole of the driver itself."""
    name = str(name or "")
    if not name or name == PR_FROM_DRIVER:
        return None
    return find_radiator(name, extra=user_radiators())


def radiator_note(radiator: PassiveRadiator) -> str:
    """One line about a radiator: the hole it asks for and the sheet the numbers came from."""
    parts = []
    if radiator.cutout > 0:
        parts.append(tr("radiator seat Ø {d} mm").format(d=f"{radiator.cutout:g}"))
    if radiator.depth > 0:
        parts.append(tr("{v} mm deep").format(v=f"{radiator.depth:g}"))
    if radiator.bolts > 0 and radiator.bolt_circle > 0:
        parts.append(tr("{n} bolts on Ø {d} mm").format(n=int(radiator.bolts),
                                                        d=f"{radiator.bolt_circle:g}"))
    if not parts:
        parts.append(tr("no sizes known"))
    return ", ".join(parts) + ". " + (radiator.source or tr("no datasheet known"))


def user_cds() -> list[CompressionDriver]:
    """The compression drivers the user added himself, as the setting keeps them."""
    return st.cds_from_json(str(qsettings().value(st.SETTING_CD, "") or ""))


def save_user_cds(drivers: list[CompressionDriver]):
    """Keep the horn drivers of the user; an empty list is no list at all."""
    qsettings().setValue(st.SETTING_CD, st.cds_to_json(list(drivers or [])))
    qsettings().sync()


def all_cds() -> list[CompressionDriver]:
    """Every horn driver to choose from: the generic ones first, then the ones of the user."""
    return st.known_cd() + user_cds()


def cd_named(name: str) -> CompressionDriver:
    """The chosen horn driver by name; the default one when the name remembers nothing."""
    return st.find_cd(str(name or ""), extra=user_cds()) or st.default_cd()


def _value(value, fallback: float) -> float:
    """The number an options dict holds: one that is no number, or no finite one, falls back
    on `fallback`, because a design that was kept may hold anything."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float(fallback)
    return out if math.isfinite(out) else float(fallback)


def _extras(o: dict) -> dict:
    """The keywords of the room and the cable of an options dict, for all three models.

    The air is the state the cabinet is calculated in and ``speaker_air`` keeps it, so a
    temperature out of the range of a room is corrected there; the mass on the cone and the
    distance are numbers as they stand. The cable is asked in metres and square millimetres,
    because that is what one buys, and turned into the ohm the amplifier sees with
    ``speaker_box.cable_resistance``.
    """
    ohm = sb.cable_resistance(_value(o.get("cable_len"), 0.0),
                              _value(o.get("cable_mm2"), sb.CABLE_MM2))
    return {"air": sa.Air(_value(o.get("air_temp"), sa.DEFAULT.temp_c),
                          _value(o.get("air_hum"), sa.DEFAULT.humidity),
                          _value(o.get("air_press"), sa.DEFAULT.pressure_hpa)),
            "added_mass": max(0.0, _value(o.get("added_mass"), 0.0)),
            "distance": _value(o.get("distance_m"), sb.R_MIC),
            "r_source": ohm}


def _passive(o: dict) -> dict:
    """The keywords of the radiator page, with the area in the square metres of the model.

    The page asks for the area in square centimetres, because that is what a datasheet of a
    passive unit gives; 0 means the cone of the driver itself. The grams are those of one
    radiator, also when the box has more than one of them.

    What is cut follows from the radiator that was chosen: an entry of the library brings its
    own seat, frame, depth and screws, the marker takes the sizes of the driver, and nothing
    chosen cuts nothing at all. The physics stay what stands in the fields, so a sheet can be
    corrected without arguing with the library.
    """
    out = {"pr_sd": max(0.0, _value(o.get("pr_sd_cm2"), 0.0)) * 1e-4,
           "pr_side": str(o.get("pr_side") or "front")}
    name = str(o.get("pr_radiator") or "")
    radiator = radiator_named(name)
    if radiator is not None:
        out.update(pr_model=radiator.name, pr_cutout=radiator.cutout,
                   pr_frame=radiator.frame, pr_depth=radiator.depth,
                   pr_bolts=radiator.bolts, pr_bolt_circle=radiator.bolt_circle,
                   pr_bolt_d=radiator.bolt_d)
    elif name == PR_FROM_DRIVER:
        out.update(pr_model="", pr_depth=sb.PR_DEPTH)
    return out


#: the measured curves a two-way top can be loaded with: the field they ride in and the kind of
#: file they came from
MEASURED = (("woofer_frd", "frd"), ("woofer_zma", "zma"),
            ("cd_frd", "frd"), ("cd_zma", "zma"))
#: per kind of measurement the words of the picker, the files it shows and the reader
MEASURED_KINDS = {"frd": (tr("Measured response"), "*.frd", smeas.read_frd),
                  "zma": (tr("Measured impedance"), "*.zma", smeas.read_zma)}
#: per driver of a two-way top the curves of it and the note that names the files
MEASURED_DRIVERS = {"woofer": ("woofer_frd", "woofer_zma"), "cd": ("cd_frd", "cd_zma")}


def curve_of(options: dict, field: str) -> dict:
    """The measured curve an options dict carries under `field`; nothing when it carries none.

    What the fields of the dialog and a setting hold is the compact text of ``speaker_measure``;
    a curve that is already a dict - one a document kept that way - is taken as it is.
    """
    raw = (options or {}).get(field)
    if isinstance(raw, dict):
        return raw
    return smeas.curve_from_json(raw) if raw else {}


def measured_to_json(measured: dict) -> str:
    """What was measured, as the text of a setting; nothing measured is nothing at all."""
    return json.dumps({field: {"name": got[0], "curve": got[1]}
                       for field, got in (measured or {}).items() if got},
                      separators=(",", ":"))


def measured_from_json(text: str) -> dict:
    """What was measured, back out of the text of the setting; rubbish is nothing measured.

    The curve is read through ``speaker_measure``, so a setting that was edited by hand - or one
    that a newer version wrote in another shape - gives nothing rather than a curve of nonsense.
    The name of the file comes with it, because the hand wants to see what is in force.
    """
    try:
        data = json.loads(str(text or ""))
    except (ValueError, TypeError):
        return {}
    out = {}
    if not isinstance(data, dict):
        return {}
    for field, _kind in MEASURED:
        got = data.get(field)
        if not isinstance(got, dict):
            continue
        curve = smeas.curve_from_json(got.get("curve"))
        if curve:
            out[field] = (str(got.get("name") or ""), smeas.curve_to_json(curve))
    return out


def curve_stem(name: str) -> str:
    """The name of a cabinet as a file may be called: no path and no character a disk refuses."""
    text = str(name or "").strip()
    for bad in '\\/:*?"<>|':
        text = text.replace(bad, "-")
    text = text.replace(" ", "-")
    while "--" in text:
        text = text.replace("--", "-")
    return text.strip("-.") or "volura"


def curve_files(options: dict, stem: str) -> dict:
    """The files the curves of a design are written as: per name its kind and its columns.

    A loudspeaker program wants the level on axis as an FRD and the load of the amplifier as a ZMA;
    a two-way top has the two branches of its crossover beside them, because that is where a
    crossover is judged. The impedance is written as its absolute value with the phase that belongs
    to it; a box and a horn are modelled without a phase, so their level is a magnitude without one.
    """
    _design, built, curves = design_and_response(options)
    f = np.asarray(curves["freqs"], dtype=float)
    if isinstance(built, st.Design):
        got = st.export_curves(built)
        return {f"{stem}.frd": ("frd", f, got["spl"]["db"], got["spl"]["phase_deg"]),
                f"{stem}-woofer.frd": ("frd", f, got["woofer"]["db"], got["woofer"]["phase_deg"]),
                f"{stem}-horn.frd": ("frd", f, got["cd"]["db"], got["cd"]["phase_deg"]),
                f"{stem}.zma": ("zma", f, got["impedance"]["ohm"],
                                got["impedance"]["phase_deg"])}
    z = np.asarray(curves["impedance"], dtype=complex)
    files = {f"{stem}.frd": ("frd", f, np.asarray(curves["spl"], dtype=float), None),
             f"{stem}.zma": ("zma", f, np.abs(z), np.degrees(np.angle(z)))}
    if isinstance(built, shl.Design):
        # a horn-loaded top has two branches of its own, the midbass on its horn and the
        # horn driver on its waveguide; they are levels without a phase, as the graphs
        # show them
        for key, name in (("mid", "-mid"), ("cd", "-horn")):
            files[f"{stem}{name}.frd"] = ("frd", f, np.asarray(curves[key],
                                                               dtype=float), None)
    return files


def _top_design(o: dict, driver) -> st.Design:
    """The Design of a two-way top from the options dict.

    The fields of the woofer box are those of part 1 and mean the same there; the top itself
    asks for the horn driver, the coverage and the crossover. A length, a crossover frequency,
    a pattern frequency or an attenuation of 0 is left for the rules of ``speaker_top``, and
    the box the woofer lives in is the one chosen on the Top page, not the cabinet type. The
    waveguide opens on the baffle of the cabinet, so it always radiates into a half space. The
    values a search found ride along in ``custom_parts``: they ask nothing of the fields and only
    change the values the ladder of the books is built with. A curve that was measured replaces
    the model of the driver it belongs to, level, phase and impedance alike.
    """
    return st.Design(driver.with_qts(), cd_named(o.get("cd")),
                     count=o.get("count", 1),
                     wiring=o.get("wiring", "parallel"),
                     box=o.get("top_box", "vented"),
                     alignment=o.get("alignment", "flat"),
                     qtc=o.get("qtc", sb.QTC_FLAT),
                     vb=o.get("vb", 0.0),
                     fb=o.get("fb", 0.0),
                     port_kind=o.get("port_kind", "slot"),
                     port_count=o.get("port_count", 1),
                     port_area=o.get("port_area", 0.0),
                     port_side=o.get("port_side", "bottom"),
                     printed_port=bool(o.get("printed_port", True)),
                     thickness=float(o.get("thickness", defaults()["thickness"])),
                     joints=o.get("joints", "butt"),
                     shape=o.get("shape", "golden"),
                     lock_width=o.get("lock_width", 0.0),
                     lock_height=o.get("lock_height", 0.0),
                     extra=o.get("extra", 0.0),
                     terminal=o.get("terminal", 70.0),
                     space=str(o.get("cabinet_space", "floor")),
                     free_space=str(o.get("cabinet_space", "floor")) != "floor",
                     power=o.get("power", 0.0),
                     filters=bool(o.get("filters", True)),
                     hipass=o.get("hipass", 0.0),
                     th_h=o.get("th_h", st.TH_H),
                     th_v=o.get("th_v", st.TH_V),
                     f_ctrl=o.get("f_ctrl", 0.0),
                     length=o.get("wg_length", 0.0),
                     wg_roll=o.get("wg_roll", 0.0),
                     fx=o.get("fx", 0.0),
                     order=o.get("order", "LR4"),
                     pad=o.get("pad", 0.0),
                     zobel=bool(o.get("zobel", True)),
                     cd_offset=o.get("cd_offset", 0.0),
                     bsc=bool(o.get("bsc", False)),
                     lossy=bool(o.get("lossy", False)),
                     wire=o.get("wire", st.WIRE_DEFAULT),
                     core=str(o.get("core", "air")),
                     cap_type=str(o.get("cap_type", "film")),
                     crest=o.get("crest", st.CREST_DEFAULT),
                     edge=o.get("edge", "square"),
                     edge_r=o.get("edge_r", 18.0),
                     recess=o.get("recess", 0.0),
                     custom_parts=o.get("custom_parts"),
                     woofer_frd=curve_of(o, "woofer_frd"),
                     woofer_zma=curve_of(o, "woofer_zma"),
                     cd_frd=curve_of(o, "cd_frd"),
                     cd_zma=curve_of(o, "cd_zma"),
                     **_extras(o))


def _hl_top_design(o: dict, driver) -> shl.Design:
    """The Design of a horn-loaded top from the options dict.

    The horn of its midbass has fields of its own, because its ranges are those of a midbass and
    not of a bass horn; the horn driver, the waveguide and the crossover are those of the two-way
    top and come from the Top page. A cutoff, a length, a chamber or an attenuation of 0 is left
    for the rules of ``speaker_hornload``, and ``automatic`` lets ``align`` look for the pair.
    """
    return shl.Design(driver.with_qts(), cd_named(o.get("cd")),
                      count=o.get("count", 1),
                      wiring=o.get("wiring", "parallel"),
                      alignment=o.get("hl_alignment", "automatic"),
                      flare=o.get("hl_flare", "exponential"),
                      compression=o.get("hl_compression", shl.COMPRESSION),
                      fc=o.get("hl_fc", shl.FC_DEFAULT),
                      length=o.get("hl_length", 0.0),
                      vtc=o.get("hl_vtc", 0.0),
                      vrc=o.get("hl_vrc", 0.0),
                      thickness=float(o.get("thickness", defaults()["thickness"])),
                      joints=o.get("joints", "butt"),
                      extra=o.get("extra", 0.0),
                      terminal=o.get("terminal", 70.0),
                      free_space=bool(o.get("free_space", False)),
                      power=o.get("power", 0.0),
                      filters=bool(o.get("filters", True)),
                      hipass=o.get("hipass", 0.0),
                      th_h=o.get("th_h", st.TH_H),
                      th_v=o.get("th_v", st.TH_V),
                      f_ctrl=o.get("f_ctrl", 0.0),
                      wg_length=o.get("wg_length", 0.0),
                      fx=o.get("fx", 0.0),
                      order=o.get("order", "LR4"),
                      pad=o.get("pad", 0.0),
                      zobel=bool(o.get("zobel", True)),
                      cd_offset=o.get("cd_offset", 0.0),
                      bsc=bool(o.get("bsc", False)),
                      edge=o.get("edge", "square"),
                      edge_r=o.get("edge_r", 18.0),
                      recess=o.get("recess", 0.0))


def _bandpass_design(o: dict, driver) -> bp.Design:
    """The Design of a bandpass subwoofer from the options dict.

    The dialog asks the areas of the ports in cm2 and the area of the horn mouth in cm2, while
    the Design wants m2 of **one** of them; a volume, a tuning or an area of 0 is left for the
    rules of ``speaker_bandpass``, which fill it in from the driver, and ``align`` may then
    search it. The count, the wiring, the power and the room are those the other types have.
    """
    def area(key: str) -> float:
        return _value(o.get(key), 0.0) / 1e4

    return bp.Design(driver.with_qts(),
                     kind=str(o.get("bp_kind", "4th")),
                     count=o.get("count", 1),
                     wiring=o.get("wiring", "parallel"),
                     vr=_value(o.get("bp_vr"), 0.0),
                     vf=_value(o.get("bp_vf"), 0.0),
                     fb=_value(o.get("bp_fb"), 0.0),
                     fr=_value(o.get("bp_fr"), 0.0),
                     af=area("bp_af"),
                     ar=area("bp_ar"),
                     horn_length=_value(o.get("bp_length"), 0.0),
                     horn_mouth=area("bp_mouth"),
                     power=o.get("power", 0.0),
                     **_extras(o))


def _horn_design(o: dict, driver) -> sh.Design:
    """The Design of a horn from the options dict.

    The dialog asks the throat and mouth areas in cm2 and the size as the outer box, while the
    Design wants m2 and the inner room the horn is folded in; a value of 0 is left for `rules`
    or for a free size, exactly as in the Design itself.
    """
    t = float(o.get("thickness", defaults()["thickness"]))

    def inner(outer) -> float:
        outer = float(outer or 0.0)
        return max(0.0, outer - 2.0 * t) if outer > 0 else 0.0

    return sh.Design(driver.with_qts(),
                     horn=HORN_BOXES.get(str(o.get("box")), "front"),
                     count=o.get("count", 1),
                     wiring=o.get("wiring", "parallel"),
                     power=o.get("power", 0.0),
                     filters=bool(o.get("filters", True)),
                     hipass=o.get("hipass", 0.0),
                     lowpass=o.get("lowpass", 0.0),
                     thickness=t,
                     joints=o.get("joints", "butt"),
                     terminal=o.get("terminal", 70.0),
                     fc=o.get("fc", sh.FC_DEFAULT),
                     size=o.get("size", sh.MOUTH_SIZE),
                     flare=o.get("flare", "exponential"),
                     compression=o.get("compression", sh.COMPRESSION),
                     st=float(o.get("st_cm2", 0.0) or 0.0) / 1e4,
                     sm=float(o.get("sm_cm2", 0.0) or 0.0) / 1e4,
                     length=o.get("length", 0.0),
                     tap=o.get("tap", 0.0),
                     vtc=o.get("vtc", 0.0),
                     vrc=o.get("vrc", 0.0),
                     space=o.get("space", "half"),
                     width=inner(o.get("horn_width", 0.0)),
                     depth=inner(o.get("horn_depth", 0.0)),
                     height=inner(o.get("horn_height", 0.0)),
                     **_extras(o))


def design_from_options(options: dict):
    """The Design of an options dict: a horn box gives a horn, either top its design, a
    bandpass a bandpass, the rest a box."""
    o = dict(options or {})
    driver = driver_named(o.get("driver"))
    if is_top(o.get("box")):
        return _top_design(o, driver)
    if is_horn_top(o.get("box")):
        return _hl_top_design(o, driver)
    if is_bandpass(o.get("box")):
        return _bandpass_design(o, driver)
    if is_horn(o.get("box")):
        return _horn_design(o, driver)
    fields = {key: o[key] for key in OPTION_FIELDS if key in o}
    fields["space"] = str(o.get("cabinet_space", "floor"))    # where the cabinet stands
    fields.update(_extras(o))
    fields.update(_passive(o))
    fields["dsp"] = dsp_chain(o)
    return sb.Design(driver.with_qts(), **fields)


def top_cut_list_rows(design) -> list:
    """The panels to saw for a top: the wooden panels of the woofer box it stands on."""
    rows = []
    for it in st.top_design_panels(design):
        pts = np.asarray(it["panel"].points, dtype=float)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        rows.append({"name": it["label"], "width": math.ceil(float(hi[0] - lo[0])),
                     "height": math.ceil(float(hi[1] - lo[1])),
                     "thickness": it["panel"].thickness, "qty": 1, "note": it["note"]})
    return rows


def top_built(design) -> "st.Design":
    """The top with the volume and the tuning its alignment gives the woofer box.

    ``speaker_box.built_design`` has no twin here, because a top is a box with a top on it:
    what is really built follows from the box of the woofer, and everything else on the design
    is already a choice of the user.
    """
    box = st.box_design(design)
    return design.with_(vb=box.vb, fb=box.fb)


def bandpass_built(design, alignment: str = "automatic"):
    """The bandpass as it is really built: what its rules fill in, or the flattest band that
    ``speaker_bandpass.align`` searches over what the fields left at 0.

    A bandpass carries no alignment in its Design the way a box of part 1 does; the alignment
    of its page says which of the two this is. Manual is what the hand filled in and nothing
    else; automatic is the search, which never touches a field the hand filled in and only
    looks for the chambers and the tunings that make the band flat.
    """
    return bp.rules(design) if str(alignment) == "manual" else bp.align(design)


def bandpass_summary(built) -> list:
    """The bandpass as rows for the dialog: (name, value), both ready to show.

    The shape ``speaker_box.summary`` gives, over what ``speaker_bandpass`` and
    ``speaker_bandpass_cab`` know: the two chambers with their tunings, the ports that are cut
    for them, the band the box plays and the boards it is built of.
    """
    cab = bpc.cabinet(built)
    band = bp.bandwidth(built)
    bw, bd, bh = cab["inner"]
    d = built
    rows = [(tr("Driver"), f"{d.driver.brand} {d.driver.name}".strip() or tr("unknown")),
            (tr("Drivers"), str(d.count)),
            (tr("Cabinet type"), tr("Bandpass")),
            (tr("Kind"), str(BANDPASS_LABELS.get(d.kind, d.kind))),
            (tr("Rear volume"), tr("{v} litre").format(v=round(d.vr, 1))),
            (tr("Front volume"), tr("{v} litre").format(v=round(d.vf, 1))),
            (tr("Front tuning"), tr("{f} Hz").format(f=round(d.fb, 1)))]
    if d.kind == "6th":
        rows.append((tr("Rear tuning"), tr("{f} Hz").format(f=round(d.fr, 1))))
    for port in cab["ports"]:
        chamber = str(tr("front chamber")) if port["chamber"] == "front" else str(
            tr("rear chamber"))
        text = tr("{a} cm2, {l} mm long").format(a=round(port["area"] * 1e4),
                                                 l=round(port["length"]))
        if port.get("kind") == "slot" and int(port.get("used", 0)) > 1:
            # the duct turns back and forth through its chamber instead of in one straight run
            text += ", " + str(tr("folded"))
        rows.append((tr("Port of the {chamber}").format(chamber=chamber), text))
    rows.append((tr("Cabinet size"), "{0:g} x {1:g} x {2:g} mm".format(bw, bd, bh)))
    rows.append((tr("Pass band"), tr("{lo} - {hi} Hz").format(lo=round(band["f3_lo"]),
                                                              hi=round(band["f3_hi"]))))
    return rows


def built_design(design, alignment: str = "automatic"):
    """The design as it is really built, be it a box, a horn, a bandpass or one of the two tops."""
    if isinstance(design, shl.Design):
        return shl.built_design(design)
    if isinstance(design, st.Design):
        return top_built(design)
    if isinstance(design, bp.Design):
        return bandpass_built(design, alignment)
    mod = sh if isinstance(design, sh.Design) else sb
    return mod.built_design(design)


def design_and_response(options: dict) -> tuple:
    """The Design of an options dict, that design as it is really built, and its curves.

    The one road from the fields of the dialog to the curves: the cabinet that is shown now and
    every design that was kept as a reference go through here, so a reference can never be
    drawn with another model than the one the dialog would have made of it.
    """
    o = dict(options or {})
    design = design_from_options(o)
    if isinstance(design, shl.Design):
        built = shl.built_design(design)
        return design, built, shl.response(built)
    if isinstance(design, st.Design):
        built = top_built(design)
        return design, built, st.response(built)
    if isinstance(design, bp.Design):
        built = bandpass_built(design, o.get("bp_alignment", "automatic"))
        return design, built, bp.response(built)
    if isinstance(design, sh.Design):
        built = sh.built_design(design)
        return design, built, sh.response(built.driver, built)
    built = sb.built_design(design)
    return design, built, sb.response(built.driver, built)


def response_from_options(options: dict) -> dict:
    """The response dict of an options dict, be it a box, a horn or a top."""
    return design_and_response(options)[2]


def reference_curves(options: dict) -> tuple:
    """The curves of a kept design, and the reason there are none.

    A reference is drawn with the data of the driver it was kept with, so a driver that was
    removed since or a design that cannot be built may never break a graph: what is wrong is
    said in the list instead, and there is no curve to draw.
    """
    name = str((options or {}).get("driver") or "")
    if not name:
        return {}, tr("This design has no driver.")
    if find_driver(name, extra=user_drivers()) is None:
        return {}, tr("The driver {name} of this design is gone.").format(name=name)
    try:
        return response_from_options(options), ""
    except ValueError as e:                      # what was kept cannot be built any more
        return {}, str(e)
    except Exception as e:                       # the model must never crash the dialog
        return {}, tr("The cabinet could not be computed: {error}").format(error=e)


#: the lines of the "Compare" tab: the numbers a cabinet is judged by, in the order it shows them
COMPARE_ROWS = (tr("Low end -3 dB"), tr("Low end -10 dB"), tr("Sensitivity"),
                tr("Maximum SPL"), tr("Outer size"), tr("Net volume"), tr("Boards"),
                tr("Peak excursion"), tr("Port velocity"))
#: the word for a number a design does not have: a sealed box has no port, and the curves of a
#: top say nothing about the cone or the duct of its woofer box
NO_NUMBER = "-"


def _band_edges(curves: dict) -> tuple:
    """Hz, where the curve of a response falls 3 and 10 dB below the level of its band.

    The same road as ``speaker_box.bandwidth``, but over the curves that are already there -
    those of the box, of the horn or of the top - so comparing never computes a second response.
    """
    f = np.asarray(curves["freqs"], dtype=float)
    s = np.asarray(curves["spl"], dtype=float)
    if "filter_db" in curves:
        # the low end of the cabinet itself, as speaker_box.bandwidth counts it: with the low-pass
        # in the level, the plateau would be read in its stop band and f3 come out far too low
        s = s - np.asarray(curves["filter_db"], dtype=float)
    keep = (f >= sb.BAND_LO) & (f <= sb.BAND_TOP)
    if not keep.any():
        keep = np.ones(f.shape, dtype=bool)
    fb, sv = f[keep], s[keep]
    top = sv[fb >= np.percentile(fb, 75)]
    plateau = float(np.median(top)) if top.size else float(np.max(sv))
    i0 = int(np.argmax(sv))
    return sb.edge(fb, sv, i0, plateau, 3.0), sb.edge(fb, sv, i0, plateau, 10.0)


def _peak(curves: dict, key: str) -> float | None:
    """The highest point of one curve of a response, or None when that curve is not there.

    The curves are those of the full power of the design - ``power_used``, what the datasheet
    says the driver handles or what the user filled in - so their peak is the peak at full power.
    """
    curve = curves.get(key)
    if curve is None or not np.size(curve):
        return None
    peak = float(np.max(np.asarray(curve, dtype=float)))
    return peak if math.isfinite(peak) else None


def _bandpass_edges(curves: dict) -> tuple:
    """Hz, where the band of a bandpass falls 3 and 10 dB below the level of the band itself.

    A box of part 1 is a low-pass with its plateau at the top of the range, so its low end is
    read against that plateau; the band of a bandpass lies in the middle of the curve - the
    rear chamber is the high-pass at the bottom, the front chamber and its port the low-pass
    at the top - and its level is the loudest point of the band, the way
    ``speaker_bandpass.bandwidth`` counts it. A bandpass read against the stop band above it
    takes the edge of the graph for its low end.
    """
    f = np.asarray(curves["freqs"], dtype=float)
    s = np.asarray(curves["spl"], dtype=float)
    keep = (f >= bp.BAND_LO) & (f <= bp.BAND_HI)
    if not keep.any():                      # a band the curve does not even cover
        keep = np.ones(f.shape, dtype=bool)
    level = float(np.max(s[keep]))
    # from the first note of the band down over the whole curve: the band of a bandpass starts
    # on its rising side, so a band cut out of the curve would stop at that first note
    i0 = int(np.argmax(keep))
    return sb.edge(f, s, i0, level, 3.0), sb.edge(f, s, i0, level, 10.0)


def boards_mass(rows: list, material) -> float:
    """kg, the board of a cut list: every panel times the density of the wood it is sawn from."""
    rho = float(sb.MATERIALS.get(str(material), sb.MATERIALS[sb.BRACE_MATERIAL])["rho"])
    return sum(float(row["width"]) * float(row["height"]) * float(row["thickness"])
               * max(1, int(row.get("qty") or 1)) * 1e-9 * rho for row in rows)


def compare_rows(options: dict, got: tuple = None, built=None) -> list:
    """The numbers of one design for the "Compare" tab, as the (name, value) rows of the summary.

    `got` is what ``reference_curves`` gave for this design; the job that draws the references
    works out their numbers in the same run, so a design is never computed twice. `built` is the
    design as it is really built, when the caller already has it - the alignment of a bandpass
    and of a horn-loaded top is a search, and a column is not worth a second one of those. A
    design that cannot be computed carries its reason in every cell - a compare never has a half
    column - and a number the design does not have is a dash.
    """
    try:
        curves, why = reference_curves(options) if got is None else tuple(got)
        if not curves:
            return [(name, why or tr("Nothing to compare.")) for name in COMPARE_ROWS]
        return _compare_values(options, curves, built)
    except ValueError as e:                       # what was kept cannot be built any more
        return [(name, str(e)) for name in COMPARE_ROWS]
    except Exception as e:                        # the model must never crash the dialog
        reason = tr("The cabinet could not be computed: {error}").format(error=e)
        return [(name, reason) for name in COMPARE_ROWS]


def _compare_values(options: dict, curves: dict, built=None) -> list:
    """The rows of the "Compare" tab of a design that is there: the numbers, ready to show."""
    design = design_from_options(options)
    if built is None:
        built = built_design(design, (options or {}).get("bp_alignment", "automatic"))
    if isinstance(design, bp.Design):
        return _compare_bandpass(options, built, curves)
    top = isinstance(design, (st.Design, shl.Design))
    mod = (shl if isinstance(design, shl.Design) else st if isinstance(design, st.Design)
           else sh if isinstance(design, sh.Design) else sb)
    cab, air = mod.cabinet(design), mod.air_volume(design)
    f3, f10 = _band_edges(curves)
    if top:
        # a top is driven by volts and quotes its sensitivity at the volts of the datasheet
        sens = tr("{v} dB SPL {volts} V / 1 m").format(
            v=round(float(curves["sensitivity"]), 1), volts=f"{float(curves['volts']):g}")
    else:
        sens = tr("{v} dB SPL 1 W / 1 m").format(v=round(mod.model_sensitivity(built), 1))
    xmax = float(getattr(getattr(built, "driver", None), "xmax", 0.0) or 0.0)
    excursion = _peak(curves, "excursion_mm")
    port = _peak(curves, "port_ms")
    loudest = _peak(curves, "max_spl")
    w, d, h = (float(v) for v in cab["outer"])
    return [
        (tr("Low end -3 dB"), tr("{f} Hz").format(f=round(f3, 1))),
        (tr("Low end -10 dB"), tr("{f} Hz").format(f=round(f10, 1))),
        (tr("Sensitivity"), sens),
        (tr("Maximum SPL"), NO_NUMBER if loudest is None
         else tr("{v} dB SPL").format(v=round(loudest, 1))),
        (tr("Outer size"), "{0} x {1} x {2} mm".format(round(w), round(d), round(h))),
        (tr("Net volume"), tr("{v} litre").format(v=round(float(air["net"]), 1))),
        (tr("Boards"), tr("{v} kg").format(v=round(boards_mass(cut_list_rows(options),
                                                              options.get("material")), 1))),
        (tr("Peak excursion"), NO_NUMBER if not excursion
         else tr("{v} mm, Xmax {x} mm").format(v=round(excursion, 1), x=round(xmax, 1))),
        (tr("Port velocity"), NO_NUMBER if not port
         else tr("{v} m/s").format(v=round(port, 1))),
    ]


def _compare_bandpass(options: dict, built, curves: dict) -> list:
    """The rows of the "Compare" tab of a bandpass, from the model of the bandpass itself.

    A bandpass is no box of part 1, so it has neither an air volume nor a sensitivity of
    ``speaker_box``; what it is built of are its two chambers, and its level is quoted at one
    watt and one metre, as a sensitivity always is. There is no maximum of its own, because
    the lumped circuit says nothing about where the cone or the port stops.
    """
    cab = bpc.cabinet(built)
    f3, f10 = _bandpass_edges(curves)
    sens = float(np.max(bp.response(built.with_(distance=1.0), power=1.0)["spl"]))
    xmax = float(getattr(getattr(built, "driver", None), "xmax", 0.0) or 0.0)
    excursion = _peak(curves, "excursion_mm")
    port = _peak(curves, "port_ms")
    w, d, h = (float(v) for v in cab["outer"])
    return [
        (tr("Low end -3 dB"), tr("{f} Hz").format(f=round(f3, 1))),
        (tr("Low end -10 dB"), tr("{f} Hz").format(f=round(f10, 1))),
        (tr("Sensitivity"), tr("{v} dB SPL 1 W / 1 m").format(v=round(sens, 1))),
        (tr("Maximum SPL"), NO_NUMBER),
        (tr("Outer size"), "{0} x {1} x {2} mm".format(round(w), round(d), round(h))),
        (tr("Net volume"), tr("{v} litre").format(v=round(built.vr + built.vf, 1))),
        (tr("Boards"), tr("{v} kg").format(v=round(boards_mass(cut_list_rows(options),
                                                              options.get("material")), 1))),
        (tr("Peak excursion"), NO_NUMBER if not excursion
         else tr("{v} mm, Xmax {x} mm").format(v=round(excursion, 1), x=round(xmax, 1))),
        (tr("Port velocity"), NO_NUMBER if not port
         else tr("{v} m/s").format(v=round(port, 1))),
    ]


def cut_list_rows(options: dict) -> list:
    """The panels to saw, as the rows of the cut list of the box, the horn, the bandpass or the
    top."""
    design = design_from_options(options)
    if isinstance(design, shl.Design):
        return shl.cut_list(design)
    if isinstance(design, st.Design):
        return top_cut_list_rows(design)
    if isinstance(design, bp.Design):
        return bpc.cut_list(design)
    mod = sh if isinstance(design, sh.Design) else sb
    return mod.cut_list(design)


def cut_list_text(options: dict) -> str:
    """The cut list as text for the clipboard: a header and a line per panel, tabs between."""
    head = (tr("Panel"), tr("Width"), tr("Height"), tr("Thickness"), tr("Qty"), tr("Note"))
    lines = ["\t".join(head)]
    for row in cut_list_rows(options):
        lines.append("\t".join(str(row[key]) for key in
                               ("name", "width", "height", "thickness", "qty", "note")))
    return "\n".join(lines)


def part_rating(row: dict) -> str:
    """The last column of the parts list: the rating to order, or what says that it is not enough.

    A coil burns nothing in its own right and a capacitor is not bought for watts, so neither of
    them asks for a rating; a resistor whose burn is more than the biggest rating that is wound
    has no rating either, and there the honest word is "not enough".
    """
    rating = float(row.get("rating") or 0.0)
    if rating:
        return f"{rating:g} W"
    if float(row.get("dcr") or 0.0) or float(row.get("esr") or 0.0):
        return ""
    return tr("not enough") if float(row.get("watts") or 0.0) > st.POWER_RATINGS[-1] else ""


def part_detail(row: dict) -> str:
    """What more the shop has to know about a part: the wire a coil is wound in and what that
    wire costs in ohm, the loss of a capacitor and the voltage it has to hold. Empty for the
    ideal parts of the default design, which know nothing about either.
    """
    bits = []
    wire = float(row.get("wire") or 0.0)
    dcr = float(row.get("dcr") or 0.0)
    esr = float(row.get("esr") or 0.0)
    volts = float(row.get("v_rating") or 0.0)
    if wire:
        bits.append(f"{wire:g} mm")
    if dcr:
        bits.append(f"{dcr:.2f} ohm")
    if esr:
        bits.append(f"{esr:g} ohm")
    if volts:
        bits.append(f"{volts:g} V")
    return ", ".join(bits)


def parts_text(rows: list) -> str:
    """The parts of the crossover as text for the clipboard: a header and a line per component."""
    head = (tr("Branch"), tr("Position"), tr("What"), tr("Design value"), tr("Order"),
            tr("Detail"), tr("Rating"))
    lines = ["\t".join(head)]
    for row in rows:
        lines.append("\t".join(str(text) for text in (
            row["branch"], row["pos"], row["what"], row["ideal"], row["value"],
            part_detail(row), part_rating(row))))
    return "\n".join(lines)


def shop_value(row: dict) -> str:
    """The value as it is ordered: a coil says in what wire it is wound, which is what a coil is
    bought for when the user winds it himself."""
    text = str(row["value"])
    wire = float(row.get("wire") or 0.0)
    return f"{text}, {wire:g} mm" if wire else text


def shop_rating(row: dict) -> str:
    """What a part of the shop list is bought for: the W of a resistor, and for a capacitor the
    V it has to hold, which is the number a capacitor is sold by. Empty when nothing burns
    enough to ask for a rating and nothing is rated."""
    rating = float(row.get("rating") or 0.0)
    if rating:
        return f"{rating:g} W"
    volts = float(row.get("v_rating") or 0.0)
    return f"{volts:g} V" if volts else ""


def shop_cells(row: dict) -> tuple:
    """One row of the shop list as the six texts the table and the clipboard both show."""
    return (row["ref"], row["what"], shop_value(row), shop_rating(row),
            f"{float(row.get('watts') or 0.0):.1f}", row["where"])


def shop_head() -> tuple:
    """The columns of the shop list: the reference, the part, and where it goes in the ladder."""
    return (tr("Ref"), tr("Part"), tr("Value"), tr("Rating"), tr("Burns"), tr("Where"))


def shop_text(rows: list) -> str:
    """The shop list of the crossover as text for the clipboard: a header and a line per part."""
    lines = ["\t".join(shop_head())]
    for row in rows:
        lines.append("\t".join(str(text) for text in shop_cells(row)))
    return "\n".join(lines)


def _number(field) -> float:
    """A remembered number of the dialog, or the default that belongs to the field."""
    default = defaults()[field]
    try:
        return type(default)(float(qsettings().value(SETTING + field, default)))
    except (TypeError, ValueError):
        return default


def _set_number(box, value):
    """A stored number back in its field, as the box can take it; a wild one is left alone."""
    try:
        box.setValue(type(box.value())(float(value)))
    except (TypeError, ValueError):
        pass


def _choice(field, table):
    """The data of a remembered combo box choice; the default when it names nothing."""
    want = str(qsettings().value(SETTING + field, "") or "")
    for data, _label in table:
        if str(data) == want:
            return data
    return CHOICES[field][0]


def _kit_prices() -> dict:
    """The prices of the Costs page: the defaults of `speaker_kit`, with the prices the hand
    typed stored as JSON; a price that is no number is left at its default."""
    prices = dict(speaker_kit.DEFAULT_PRICES)
    try:
        saved = json.loads(str(qsettings().value(SETTING + "kit_prices", "") or ""))
    except (TypeError, ValueError):
        saved = {}
    if isinstance(saved, dict):
        for key, value in saved.items():
            if key in prices:
                try:
                    prices[key] = max(0.0, float(value))
                except (TypeError, ValueError):
                    pass
    return prices


def _port_entry(kind: str) -> dict:
    """What a kind of port is worth; an unknown one is a round tube, like in the Design."""
    return sb.PORT_KINDS.get(str(kind), sb.PORT_KINDS["round"])


def _option_label(option: dict) -> str:
    """A short name for a proposed port: what it is, and the tuning it asks for."""
    text = tr("{n} x {label} {a} mm2").format(n=option["count"],
                                              label=str(_port_entry(option["kind"])["label"]),
                                              a=round(option["area"]))
    if option.get("tune"):
        text = tr("{text} at {f} Hz").format(text=text, f=round(option["fb"], 1))
    return text


def _nice_step(span: float, want: int = 5) -> float:
    """A round distance between the lines of an axis that fills about `want` steps."""
    raw = float(span) / max(1, int(want))
    if raw <= 0:
        return 1.0
    base = 10.0 ** math.floor(math.log10(raw))
    for step in (1.0, 2.0, 2.5, 5.0, 10.0):
        if raw <= step * base:
            return step * base
    return 10.0 * base


def _radiator_travels(curves) -> bool:
    """Whether a response carries the travel of a passive radiator.

    The model gives every box the curve of the diaphragm, so it is the numbers in it that say
    whether the cabinet has a radiator; a sealed or a vented one carries the curve empty.
    """
    travel = np.asarray((curves or {}).get("radiator_mm", ()), dtype=float)
    return bool(travel.size) and bool(np.any(np.abs(travel) > 1e-12))


# ---------------------------------------------------------------------- the graphs
class ResponseGraph(QWidget):
    """One curve of the cabinet over the frequency, on the axis of a measurement.

    The horizontal axis is logarithmic between 10 Hz and 1 kHz, which is the band the lumped
    model of ``speaker_box`` is worth; the vertical one follows the curve that is shown. A
    dashed line marks the limit that belongs to the graph - the maximum excursion of the
    driver, the speed at which a port starts to chuff - so that the eye sees straight away
    where the cabinet goes over the line.

    On the response graph a second, gray dashed curve shows the cabinet without the filters
    of the crossover - the same SPL with `filter_db` subtracted again - so the gap between
    the two lines is what the subsonic filter and the low-pass do to the box. A third, thin
    dashed line shows the DSP chain as the biquads of one sample rate play it: the blocks are
    worked out as analog prototypes, and at the rate a DSP runs at they are not quite those
    prototypes any more, the less so the further to the top of the band. The vertical range
    covers every curve that is drawn, otherwise a line would fall outside the plot.

    A graph of `GRAPH_CURVES` shows several curves at once, with their legend in a band of its
    own above the plot so that no line hides behind it; the current of an amplifier is drawn on a
    scale of its own at the right, because it is two powers of ten below the watts that belong to
    it, and a second curve of the same axis is dashed where it lies over the first.

    The plot stays light in every theme, like the sheet on the worksheet: a measurement is
    read on white, and the blue curve and the orange limit line keep their meaning then.
    """

    LEFT, TOP, RIGHT, BOTTOM = 48, 10, 12, 24      # the margins of the plot
    LEGEND_ROW = 16                                # the band of the legend of several curves
    LO, HI = sb.BAND_LO, sb.FREQ_HI                # the band of the model
    XTICKS = (10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(340, 210)
        self.setSizePolicy(QSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding))
        self.curves = None
        self.refs = ()
        self.key = GRAPHS[0][0]
        self.unit = GRAPHS[0][2]
        self.limit = 0.0
        self.message = ""
        self.series = ()
        self.limits = ()
        self.digital = None             # the chain of DSP blocks as biquads at one rate
        self.extra = 0
        self.head = 0

    def set_curve(self, curves, key: str, unit: str = "", limit: float = 0.0,
                  message: str = "", references=(), limits=(), digital=None):
        """Show `key` of a response dict; `message` says why there is nothing to show.

        `references` are the designs that were kept: the name, the colour and the response dict
        of every one of them, drawn thin behind this curve so that the two can be compared.
        `limits` are the dashed lines that stand beside the limit of the graph, each a
        `(value, colour, label)`: the Xmax of a radiator lives under that of the driver.
        `digital` is the same curve as the biquads of a DSP chain play it; None when there is
        no chain to compare.
        """
        self.curves = curves
        self.refs = tuple(references or ())
        self.key = key
        self.unit = unit or ""
        self.limit = float(limit or 0.0)
        self.message = str(message or "")
        self.limits = tuple(limits or ())
        self.digital = None if digital is None else np.asarray(digital, dtype=float)
        self.series = self._series(key)
        self.extra = 46 if any(own for *_rest, own in self.series) else 0
        self.head = self.LEGEND_ROW if self.series else 0
        self.update()

    def _series(self, key: str) -> tuple:
        """The curves of this graph: several for the graphs that show more than one.

        The maximum SPL of a box that takes the heating of its coil seriously shows both: the
        hot curve is what the box does at the power of the design, the cold one is the coil it
        is measured against, and the gap between them is what the coil costs.

        The excursion of a passive box shows the cone and the diaphragm together: they are both
        in millimetres, and it is exactly the point of the cabinet that the one travels while
        the other stands still.

        The baffle step of a cabinet that also has the floor of its room drawn shows both: the
        edges of its own front, which the cabinet is built with, and the floor it stands on, which
        it is not. The two are of the same order of size and work in opposite directions, so they
        come on one axis, beside each other.
        """
        if key == "max_spl" and self.curves is not None and "cold_max_spl" in self.curves:
            return (("max_spl", tr("Hot coil"), "#1565c0", False),
                    ("cold_max_spl", tr("Cold coil"), "#8d6e63", False))
        if key == "excursion_mm" and _radiator_travels(self.curves):
            return (("excursion_mm", tr("Driver"), "#1565c0", False),
                    ("radiator_mm", tr("Radiator"), "#8d6e63", False))
        if key == "baffle_db" and self.curves is not None and "floor_db" in self.curves:
            return (("baffle_db", tr("Edges of the front"), "#1565c0", False),
                    ("floor_db", tr("Floor of the room"), "#8d6e63", False))
        if key == "impedance" and self.curves is not None and \
                "measured_impedance" in self.curves:
            return (("impedance", tr("Designed"), "#1565c0", False),
                    ("measured_impedance", tr("Measured"), "#ef6c00", False))
        if key == "spl" and self.curves is not None and "measured_spl" in self.curves:
            # a box is measured without the filters of its crossover, so the cabinet without
            # them stays on the graph as the gray line the measured curve is to be read against
            cabinet = (("cabinet_spl", tr("Cabinet without filters"), "#9aa0a6", False),) \
                if "cabinet_spl" in self.curves else ()
            return (("spl", tr("Designed"), "#1565c0", False),) + cabinet + \
                (("measured_spl", tr("Measured"), "#ef6c00", False),)
        return GRAPH_CURVES.get(key, ())

    def sizeHint(self):
        return QSize(520, 300)

    # ------------------------------------------------------------------ painting
    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        area = self.rect().adjusted(self.LEFT, self.TOP + self.head,
                                    -(self.RIGHT + self.extra), -self.BOTTOM)
        if area.width() < 30 or area.height() < 30:
            return
        if self.series:
            self._draw_many(p, area)
            return
        data = None
        if self.curves is not None:
            freqs = np.asarray(self.curves["freqs"], dtype=float)
            values = self._values(self.key)
            keep = np.isfinite(values) & np.isfinite(freqs) & (freqs > 0)
            if int(keep.sum()) >= 2:
                data = (freqs[keep], values[keep])
        if data is None:
            p.setPen(QColor("#666666"))
            p.drawText(self.rect(), Qt.AlignCenter,
                       self.message or tr("Nothing to draw yet."))
            return
        gray = self._no_filter()
        refs = self._ref_curves()
        others = [r[3] for r in refs] + ([] if self.digital is None else [self.digital])
        lo, hi = self._limits(data[1], gray, others)
        self._draw_grid(p, area, lo, hi)
        self._draw_filter(p, area, lo, hi, gray)
        self._draw_digital(p, area, lo, hi)
        for _name, colour, f, v in refs:
            self._draw_curve(p, area, lo, hi, f, v, colour, False, 1.0)
        self._draw_limits(p, area, lo, hi)
        self._draw_curve(p, area, lo, hi, data[0], data[1], QColor("#1565c0"), False)
        self._draw_axes(p, area, lo, hi)

    def _values(self, key: str, curves=None) -> np.ndarray:
        """One curve as real numbers; an impedance as its absolute value.

        `curves` is the response dict to read: that of the dialog when nothing is given, and
        that of a kept reference when one is drawn.

        Only a complex curve (the impedance) becomes its absolute value, like on the graph of a
        top: the axis is in ohm and an amplifier sees the whole number. A level in dB or a phase
        in degrees keeps its sign. A response that does not carry the curve at all - a horn knows
        no force of the cone - gives no numbers, and the graph says there is nothing to draw.
        """
        raw = np.asarray((self.curves if curves is None else curves).get(key, ()))
        return (np.abs(raw) if np.iscomplexobj(raw) else raw).astype(float)

    def _no_filter(self):
        """The response of the box alone: the SPL with the filters of the crossover out.

        None when there is nothing to compare: another graph, no curves yet, or filters that
        do nothing at all, because then the two lines would lie exactly on each other.
        """
        if self.key != "spl" or not self.curves:
            return None
        db = np.asarray(self.curves.get("filter_db", []), dtype=float)
        spl = np.asarray(self.curves.get("spl", []), dtype=float)
        if db.size == 0 or db.shape != spl.shape:
            return None
        keep = np.isfinite(db)
        if not int(keep.sum()) or float(np.max(np.abs(db[keep]))) < 0.05:
            return None
        return spl - db

    def _main_key(self) -> str:
        """The curve a kept design is drawn for: the one of the graph, or the first of a graph
        that shows several, because a reference is one line and not a whole legend."""
        return self.series[0][0] if self.series else self.key

    def _ref_curves(self) -> list:
        """The kept designs that have a curve here: name, colour, frequencies and values."""
        key = self._main_key()
        out = []
        for name, colour, curves in self.refs:
            if not curves or key not in curves:
                continue
            freqs = np.asarray(curves.get("freqs", ()), dtype=float)
            values = self._values(key, curves)
            keep = np.isfinite(values) & np.isfinite(freqs) & (freqs > 0)
            if int(keep.sum()) >= 2:
                out.append((str(name), QColor(colour), freqs[keep], values[keep]))
        return out

    def _limits(self, values, gray=None, others=()) -> tuple:
        """The lowest and highest value of the plot: the curves, the limit line and zero.

        `others` are the curves that are drawn beside this one - the box without the filters
        and the kept references - because an axis that stops at the current curve would cut
        them off.
        """
        lo, hi = float(np.min(values)), float(np.max(values))
        for other in list(others) + ([gray] if gray is not None else []):
            keep = np.isfinite(other)
            if int(keep.sum()):
                lo = min(lo, float(np.min(other[keep])))
                hi = max(hi, float(np.max(other[keep])))
        if self.limit > 0:
            lo, hi = min(lo, self.limit), max(hi, self.limit)
        for value, *_rest in self.limits:
            lo, hi = min(lo, float(value)), max(hi, float(value))
        if self.key not in ("spl", "max_spl"):
            lo = min(lo, 0.0)
        if hi <= lo:
            hi = lo + 1.0
        pad = 0.06 * (hi - lo)
        return lo - pad, hi + pad

    def _x(self, freq: float, area) -> float:
        """Where a frequency is on the log axis."""
        span = math.log10(self.HI / self.LO)
        return area.left() + area.width() * (math.log10(max(float(freq), self.LO) / self.LO)
                                             / span)

    def _y(self, value: float, area, lo: float, hi: float) -> float:
        return area.bottom() - area.height() * (value - lo) / (hi - lo)

    def _small(self, p) -> QFont:
        font = QFont(p.font())
        font.setPointSizeF(max(6.5, float(p.font().pointSizeF()) - 1.0))
        return font

    def _tick_label(self, tick: float) -> str:
        """The number under one tick of the frequency axis."""
        return f"{tick:g}"

    def _draw_grid(self, p, area, lo, hi):
        """The thin lines of the grid, with the number of every one of them."""
        p.setFont(self._small(p))
        for tick in self.XTICKS:
            if not self.LO <= tick <= self.HI:
                continue
            x = round(self._x(tick, area))
            p.setPen(QPen(QColor("#e3e6ea"), 1.0))
            p.drawLine(int(x), area.top(), int(x), area.bottom())
            p.setPen(QColor("#666666"))
            p.drawText(QRect(int(x) - 18, area.bottom() + 4, 36, 14),
                       Qt.AlignHCenter | Qt.AlignTop, self._tick_label(tick))
        step = _nice_step(hi - lo)
        value = math.ceil(lo / step) * step
        while value <= hi + 1e-9:
            y = round(self._y(value, area, lo, hi))
            p.setPen(QPen(QColor("#e3e6ea"), 1.0))
            p.drawLine(area.left(), int(y), area.right(), int(y))
            p.setPen(QColor("#666666"))
            p.drawText(QRect(2, int(y) - 7, self.LEFT - 6, 14),
                       Qt.AlignRight | Qt.AlignVCenter, f"{value:g}")
            value += step

    def _draw_limit(self, p, area, lo, hi, value=None, colour=None, label: str = "",
                    below: bool = False):
        """The dashed line the cabinet should not go over, with what it is worth.

        Without arguments it is the limit of the graph itself; `value`, `colour`, `label` and
        `below` are for a line that stands beside it, like the Xmax of a radiator under that of
        the driver, which has to keep its own word and may not hide behind the first one.
        """
        value = float(self.limit if value is None else value)
        y = round(self._y(value, area, lo, hi))
        p.setFont(self._small(p))
        p.setPen(QPen(colour or QColor(theme.color("warn")), 1.4, Qt.DashLine))
        p.drawLine(area.left(), int(y), area.right(), int(y))
        p.drawText(QRect(area.left() + 5, int(y) + 3 if below else int(y) - 17,
                         area.width() - 10, 14),
                   Qt.AlignLeft | Qt.AlignVCenter,
                   label or f"{value:g} {self.unit}".strip())

    def _draw_limits(self, p, area, lo, hi):
        """The limit of the graph and the lines that stand beside it."""
        if self.limit > 0:
            self._draw_limit(p, area, lo, hi)
        for value, colour, label in self.limits:
            self._draw_limit(p, area, lo, hi, value, QColor(colour), label, below=True)

    def _draw_filter(self, p, area, lo, hi, gray):
        """The gray dashed line: the box of the blue curve, but without the filters."""
        if gray is None:
            return
        self._draw_curve(p, area, lo, hi, self.curves["freqs"], gray, QColor("#9aa0a6"), True)

    def _draw_digital(self, p, area, lo, hi):
        """The thin dashed line: the chain of DSP blocks as one sample rate plays it.

        Nothing is drawn without a chain: a cabinet of coils, capacitors and wood has no
        biquads to compare its response with.
        """
        if self.digital is None or self.curves is None:
            return
        self._draw_curve(p, area, lo, hi, self.curves["freqs"], self.digital,
                         QColor("#00897b"), True, 1.0)

    def _draw_curve(self, p, area, lo, hi, freqs, values, colour, dashed: bool,
                    width: float = 0.0):
        """One curve; a point outside the band or without a value is left out.

        `width` is the thickness of the line, 0 for the one that belongs to a solid or a dashed
        curve; a kept reference asks a thin one, so that it stays behind the current cabinet.
        """
        freqs = np.asarray(freqs, dtype=float)
        values = np.asarray(values, dtype=float)
        keep = np.isfinite(values) & np.isfinite(freqs) & (freqs > 0)
        if int(keep.sum()) < 2:
            return
        path = QPainterPath()
        for i, (f, v) in enumerate(zip(freqs[keep], values[keep])):
            x, y = self._x(f, area), self._y(v, area, lo, hi)
            if i == 0:
                path.moveTo(x, y)
            else:
                path.lineTo(x, y)
        p.setClipRect(area)
        p.setPen(QPen(colour, width or (1.2 if dashed else 1.8),
                      Qt.DashLine if dashed else Qt.SolidLine))
        p.drawPath(path)
        p.setClipping(False)

    def _draw_axes(self, p, area, lo, hi):
        """The frame of the plot and what the two axes mean."""
        p.setPen(QPen(QColor("#303030"), 1.0))
        p.drawRect(area)
        p.setFont(self._small(p))
        if not self.head:
            p.drawText(QRect(area.left(), 0, area.width(), self.TOP + 2),
                       Qt.AlignLeft | Qt.AlignBottom, self.unit)
        p.drawText(QRect(2, area.bottom() + 2, self.LEFT - 4, 16),
                   Qt.AlignLeft | Qt.AlignTop, "Hz")

    def _draw_many(self, p, area):
        """The curves of a graph that shows more than one, each in the colour of its legend.

        The curves that may share an axis are plotted on the one at the left; a curve with an
        axis of its own gets a scale at the right, in its own colour, with its own numbers.
        """
        main, solo = [], []
        if self.curves is not None and "freqs" in self.curves:
            freqs = np.asarray(self.curves["freqs"], dtype=float)
            for key, label, colour, own in self.series:
                if key not in self.curves:
                    continue
                values = self._values(key)
                keep = np.isfinite(values) & np.isfinite(freqs) & (freqs > 0)
                if int(keep.sum()) >= 2:
                    (solo if own else main).append(
                        (label, QColor(colour), freqs[keep], values[keep]))
        if not main and not solo:
            p.setPen(QColor("#666666"))
            p.drawText(self.rect(), Qt.AlignCenter,
                       self.message or tr("Nothing to draw yet."))
            return
        refs = self._ref_curves()
        base = np.concatenate([c[3] for c in main]) if main else solo[0][3]
        lo, hi = self._limits(base, others=[r[3] for r in refs])
        self._draw_grid(p, area, lo, hi)
        self._draw_limits(p, area, lo, hi)
        for _name, colour, f, v in refs:
            self._draw_curve(p, area, lo, hi, f, v, colour, False, 1.0)
        for _label, colour, f, v in solo:
            own_lo, own_hi = self._limits(v)
            self._draw_curve(p, area, own_lo, own_hi, f, v, colour, False)
            self._draw_scale(p, area, colour, own_lo, own_hi)
        for n, (_label, colour, f, v) in enumerate(main):
            self._draw_curve(p, area, lo, hi, f, v, colour, n > 0)
        self._draw_axes(p, area, lo, hi)
        self._draw_legend(p, area, [(label, colour) for label, colour, *_ in main + solo])

    def _draw_scale(self, p, area, colour, lo: float, hi: float):
        """The numbers of a curve that has an axis of its own, at the right of the plot."""
        p.setFont(self._small(p))
        step = _nice_step(hi - lo)
        value = math.ceil(lo / step) * step
        while value <= hi + 1e-9:
            y = round(self._y(value, area, lo, hi))
            p.setPen(colour)
            p.drawLine(area.right() + 1, int(y), area.right() + 4, int(y))
            p.drawText(QRect(area.right() + 6, int(y) - 7, self.extra, 14),
                       Qt.AlignLeft | Qt.AlignVCenter, f"{value:g}")
            value += step

    def _draw_legend(self, p, area, curves):
        """Which colour is which curve, in the free band above the plot."""
        p.setFont(self._small(p))
        x = area.left()
        for label, colour in curves:
            p.setPen(QPen(colour, 1.8))
            p.drawLine(int(x), int(self.TOP) - 4, int(x) + 16, int(self.TOP) - 4)
            wide = p.fontMetrics().horizontalAdvance(label)
            p.setPen(QColor("#303030"))
            p.drawText(QRect(int(x) + 20, 0, wide + 6, self.TOP),
                       Qt.AlignLeft | Qt.AlignVCenter, label)
            x += 30 + wide


class TopCurveGraph(ResponseGraph):
    """One curve of a top over the band a top plays.

    The graphs of part 1 stop at 1 kHz, where the lumped model ends; a top is designed to
    20 kHz and so gets the axis of `TopResponseGraph` under the single curve of
    `ResponseGraph`.
    """

    LEFT, TOP, RIGHT, BOTTOM = 46, 10, 12, 24
    LO, HI = 20.0, st.FREQ_TOP
    XTICKS = (20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0, 20000.0)

    def _tick_label(self, tick: float) -> str:
        return f"{tick / 1000:g}k" if tick >= 1000 else f"{tick:g}"


class ArrayGraph(ResponseGraph):
    """How much quieter a stack of subs is behind than in front, over the band a sub plays.

    The graphs of part 1 run from 10 Hz to 1 kHz, which is the band the lumped model of a cabinet
    is worth; an arrangement of subs is set up for the bass and nowhere else, so this one stops at
    200 Hz, where a box of half a metre is still a point as far as `speaker_array` is concerned.
    The curve is the front-to-back ratio of the stack in dB: above the line the audience hears more
    than the stage does, below it the other way round.
    """

    LEFT, TOP, RIGHT, BOTTOM = 46, 10, 12, 24
    LO, HI = sarr.BAND_LO, sarr.BAND_HI
    XTICKS = (20.0, 30.0, 50.0, 70.0, 100.0, 150.0, 200.0)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(260, 110)

    def _series(self, key: str) -> tuple:
        """The one curve of this graph, named in the band above the plot like the others."""
        if key == "f2b" and self.curves is not None:
            return (("f2b", tr("Front to back (dB)"), "#1565c0", False),)
        return ()


class PolarPlot(QWidget):
    """The pattern of a stack of subs in the horizontal plane, drawn with the painter.

    The stack stands in the middle of the circle: straight ahead is up, towards the audience, and
    straight behind is down, towards the stage.  The radius is the level in dB next to one box at
    the same spot - the outer circle is the loudest thing the curves have and every ring inside it
    is 6 dB quieter - so a pattern that reaches the outside is loud and one that hides near the
    middle is quiet, and the four rings of `speaker_array.POLAR_RINGS` are the ones a stack is read
    against.  Every curve is one frequency of the same stack, in the colour of its label above.
    """

    MARGIN, LEGEND = 10, 15                      # a little room around the circle and the labels
    STEP = 6.0                                   # dB between two rings
    LABELS = sarr.POLAR_RINGS                    # the rings that carry a number

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(140, 150)
        self.setSizePolicy(QSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed))
        self.angles = np.zeros(0)
        self.series = ()
        self.message = ""

    def set_pattern(self, angles, series, message: str = ""):
        """Show the level of the stack at `angles` degrees for every curve of `series`, each a
        `(label, colour, levels)`; `message` says why there is nothing to show."""
        self.angles = np.atleast_1d(np.asarray(angles, dtype=float))
        self.series = tuple((str(label), colour,
                             np.atleast_1d(np.asarray(levels, dtype=float)))
                            for label, colour, levels in (series or ()))
        self.message = str(message or "")
        self.update()

    def sizeHint(self):
        return QSize(168, 176)

    # ------------------------------------------------------------------ painting
    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        area = self.rect().adjusted(self.MARGIN, self.MARGIN + self.LEGEND,
                                    -self.MARGIN, -self.MARGIN)
        levels = np.concatenate([np.asarray(row[2], dtype=float) for row in self.series]) \
            if self.series else np.zeros(0)
        levels = levels[np.isfinite(levels)]
        if area.width() < 40 or area.height() < 40 or not levels.size:
            p.setPen(QColor("#666666"))
            p.drawText(self.rect(), Qt.AlignCenter,
                       self.message or tr("Nothing to draw yet."))
            return
        radius = 0.5 * min(area.width(), area.height())
        cx = area.left() + 0.5 * area.width()
        cy = area.top() + 0.5 * area.height()
        lo = min(self.LABELS)
        hi = max(0.0, float(np.max(levels)))
        span = max(1e-9, hi - lo)

        def point(angle, level) -> QPointF:
            rad = math.radians(float(angle))
            r = radius * min(1.0, max(0.0, (float(level) - lo) / span))
            return QPointF(cx - r * math.sin(rad), cy - r * math.cos(rad))

        font = QFont(p.font())
        font.setPointSizeF(max(6.5, float(p.font().pointSizeF()) - 1.0))
        p.setFont(font)
        for angle in range(0, 360, 45):
            p.setPen(QPen(QColor("#e3e6ea"), 1.0))
            p.drawLine(QPointF(cx, cy), point(angle, hi))
        for value in self.LABELS:
            if not lo <= value <= hi:
                continue
            r = radius * (value - lo) / span
            p.setPen(QPen(QColor("#c2c8ce"), 1.0))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(QPointF(cx, cy), r, r)
            text = f"{value:g}"
            wide = p.fontMetrics().horizontalAdvance(text)
            p.fillRect(QRect(int(cx - r - wide / 2) - 2, int(cy) - 7, wide + 4, 14),
                       QColor("#ffffff"))
            p.setPen(QColor("#666666"))
            p.drawText(QRect(int(cx - r - wide / 2), int(cy) - 7, wide, 14),
                       Qt.AlignCenter, text)
        p.setPen(QPen(QColor("#9aa0a6"), 1.0))
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(QPointF(cx, cy), radius, radius)
        for label, colour, values in self.series:
            pts = [point(a, v) for a, v in zip(self.angles, np.asarray(values, dtype=float))
                   if np.isfinite(v)]
            if len(pts) < 2:
                continue
            p.setPen(QPen(QColor(colour), 1.4))
            p.setBrush(Qt.NoBrush)
            p.drawPolyline(QPolygonF(pts))
        x = area.left()
        for label, colour, _values in self.series:
            p.setPen(QPen(QColor(colour), 1.8))
            p.drawLine(int(x), int(self.MARGIN) - 5, int(x) + 12, int(self.MARGIN) - 5)
            wide = p.fontMetrics().horizontalAdvance(label)
            p.setPen(QColor("#303030"))
            p.drawText(QRect(int(x) + 15, 0, wide + 2, self.MARGIN + self.LEGEND - 4),
                       Qt.AlignLeft | Qt.AlignVCenter, label)
            x += 21 + wide
        p.setPen(QColor("#666666"))
        p.drawText(QRect(int(x) + 2, 0, 30, self.MARGIN + self.LEGEND - 4),
                   Qt.AlignLeft | Qt.AlignVCenter, "Hz")
        # the four ways round the circle, inside the outer ring and over the curves: which way is
        # the stage and which way the room is what the picture is read against
        for angle, text in ((0.0, "0°"), (90.0, "90°"), (180.0, "180°"), (270.0, "270°")):
            wide = p.fontMetrics().horizontalAdvance(text)
            x = int(cx + (radius - 11) * math.cos(math.radians(angle))) - wide // 2
            y = int(cy - (radius - 11) * math.sin(math.radians(angle)))
            p.fillRect(x - 2, y - 7, wide + 4, 14, QColor("#ffffff"))
            p.setPen(QColor("#666666"))
            p.drawText(QRect(x, y, wide, 14), Qt.AlignCenter, text)


class HornSectionGraph(QWidget):
    """The horn cut open along the folds, in the same millimetres as ``speaker_horn`` gives it.

    The plane of the section is the middle of the width, so what is drawn is the (depth, height)
    of the inside: the air of every fold in blue, the wood of every board in brown, the mouth as
    a thick line on the baffle and the driver as a dashed circle. The whole is scaled to fit, so
    a small horn is not drawn as a dot in a corner of the widget.
    """

    MARGIN = 14                                            # a little room around the cabinet

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(340, 210)
        self.setSizePolicy(QSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding))
        self.section = None
        self.message = ""

    def set_section(self, section, message: str = ""):
        """Show the output of ``speaker_horn.horn_section``; `message` says why there is none."""
        self.section = section
        self.message = str(message or "")
        self.update()

    def sizeHint(self):
        return QSize(520, 300)

    # ------------------------------------------------------------------ painting
    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        area = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        if self.section is None or area.width() < 30 or area.height() < 30:
            p.setPen(QColor("#666666"))
            p.drawText(self.rect(), Qt.AlignCenter,
                       self.message or tr("Nothing to draw yet."))
            return
        depth = max(1.0, float(self.section.get("depth") or 0.0))
        height = max(1.0, float(self.section.get("height") or 0.0))
        scale = min(area.width() / depth, area.height() / height)
        ox = area.left() + 0.5 * (area.width() - depth * scale)
        oy = area.bottom() - 0.5 * (area.height() - height * scale)

        def pt(u, v) -> QPointF:
            return QPointF(ox + u * scale, oy - v * scale)

        for loop in self.section.get("air", ()):
            self._shape(p, loop, pt, QColor("#dbe7f4"), QColor("#9bb8d6"))
        for loop in self.section.get("wood", ()):
            self._shape(p, loop, pt, QColor("#c8a165"), QColor("#8a6a34"))
        p.setPen(QPen(QColor("#303030"), 1.2))
        p.setBrush(Qt.NoBrush)
        p.drawRect(QRect(int(round(ox)), int(round(oy - height * scale)),
                         int(round(depth * scale)), int(round(height * scale))))
        self._draw_mouth(p, pt)
        self._draw_driver(p, pt, scale)

    @staticmethod
    def _shape(p, loop, pt, fill, edge):
        pts = [pt(float(u), float(v)) for u, v in np.asarray(loop, dtype=float)]
        if len(pts) < 3:
            return
        p.setPen(QPen(edge, 0.8))
        p.setBrush(fill)
        p.drawPolygon(QPolygonF(pts))

    def _draw_mouth(self, p, pt):
        mouth = self.section.get("mouth") or {}
        if "v0" not in mouth:
            return
        u = float(mouth.get("u", 0.0))
        p.setPen(QPen(QColor("#c62828"), 3.0))
        p.drawLine(pt(u, float(mouth["v0"])), pt(u, float(mouth["v1"])))

    def _draw_driver(self, p, pt, scale):
        driver = self.section.get("driver") or {}
        if "u" not in driver or not float(driver.get("dia", 0.0)) > 0.0:
            return
        r = 0.5 * float(driver["dia"]) * scale
        c = pt(float(driver["u"]), float(driver["v"]))
        p.setPen(QPen(QColor("#1565c0"), 1.2, Qt.DashLine))
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(c, r, r)


def _mm3(value) -> tuple:
    """Three millimetres of the inside, and nothing at all when they are not three finite
    numbers: a map is no reason to fall over a field that holds letters."""
    try:
        out = tuple(float(v) for v in tuple(value)[:3])
    except (TypeError, ValueError):
        return ()
    return out if all(math.isfinite(v) for v in out) else ()


def _points(rows) -> list:
    """The points of the inside of a list, and nothing of what is not a point."""
    out = []
    for row in rows or ():
        got = _mm3(row)
        if got:
            out.append(got)
    return out


def _cones(rows) -> list:
    """The cones of the baffle as (x, z, radius), and nothing of what is not a cone of a size the
    air of the box can be pressed by."""
    out = []
    for row in rows or ():
        got = _mm3(row)
        if len(got) == 3 and got[2] > 0.0:
            out.append(got)
    return out


def _axes(peaks) -> tuple:
    """The places where the air moves fastest, as one tuple per axis and always three of them,
    whatever comes in."""
    out = []
    for axis in list(peaks or ())[:3]:
        spots = []
        for spot in axis or ():
            try:
                value = float(spot)
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                spots.append(value)
        out.append(tuple(spots))
    while len(out) < 3:
        out.append(())
    return tuple(out)


def _finite(value) -> float:
    """A number of a note as a finite float, and 0.0 for what is not one."""
    try:
        out = float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return out if math.isfinite(out) else 0.0


def _mode_cones(cab: dict) -> list:
    """The cones of a cabinet for the pressure map, as (x, z, radius) in millimetres of baffle:
    every place a driver stands on it, with the radius the coupling is taken over - the cone of
    the driver, cut down where it would reach past a wall."""
    bw, _bd, bh = (float(v) for v in cab["inner"])
    places = (cab.get("layout") or {}).get("drivers")
    if not places:
        port = cab.get("mouth_port")
        places = sb.driver_layout(cab["design"], bw, bh, port, cab["inner"],
                                  port is not None)["drivers"]
    radius = sm.cone_radius(cab["design"])
    out = []
    for x, z in places or ():
        r = min(radius, float(x), bw - float(x), float(z), bh - float(z))
        if r > 0.0:
            out.append((float(x), float(z), r))
    return out


class ModeMapWidget(QWidget):
    """The pressure of one note of the box over two cuts of it, painted with the painter.

    The front section is the width over the height on the plane of the baffle, seen from the
    front; the side section is the depth over the height through the centre of the cone, with the
    baffle on the left.  Those are the two cuts ``speaker_modes.section`` answers, and both are
    drawn on one scale so that the box does not change shape between them.

    The pressure of the note fills every cell of the grid from blue through white to red, so the
    two halves of a note are as far apart as the scale goes and the white is where it is nil.
    Those nodes - where a cone or a mouth hears nothing of the note - are thin dark lines; the
    cone is a circle on the front, where it sweeps the air of the box, and a thick line on the
    baffle edge of the side, where it stands; the mouths of the box are squares; and the places
    where its air moves fastest, and so where a layer of felt or foam does most, are dashed.

    The two sections are a sheet and stay light in every theme, like the other plots of this
    dialog; the letters over the sheet are dark for the same reason, while the title and the
    captions stand on the widget itself and follow the palette.
    """

    CELLS = 40                                     # the cells of a section along each axis
    MIN_H = 180                                    # a map of two sections needs room to be read
    MARGIN, TITLE, CAPTION, GAP = 10, 16, 14, 22   # around it, the title, the captions, between
    LO, MID, HI = "#2a6bb5", "#ffffff", "#c0392b"  # the pressure at -1, at 0 and at +1
    NODE = "#15181c"                               # where the pressure of the note is nil
    CONE, PORT, PEAK = "#6a1b9a", "#101010", "#2e7d32"   # the cone, the mouths, the moving air

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(self.MIN_H)
        self.setSizePolicy(QSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding))
        self.mode = None
        self.inner = (0.0, 0.0, 0.0)
        self.cones, self.mouth, self.peaks = (), (), ((), (), ())
        self.message = ""

    def set_mode(self, mode, inner_mm=(), cone_mm=(), mouth_mm=(), peaks=(), message=""):
        """Show the pressure of one note over the two cuts of the box; `message` says why there
        is none.

        `mode` is a row of ``speaker_modes.heard_modes``, `inner_mm` the inside of the box in
        millimetres, `cone_mm` its cones on the baffle as ``(x, z, radius)``, `mouth_mm` the
        points where the air gets out as ``speaker_modes.mouth_points`` gives them, and `peaks`
        the millimetres where the air of the note moves fastest, one list per axis.
        """
        self.mode = mode if isinstance(mode, dict) and mode.get("n") else None
        self.inner = _mm3(inner_mm) or (0.0, 0.0, 0.0)
        self.cones = _cones(cone_mm)
        self.mouth = _points(mouth_mm)
        self.peaks = _axes(peaks)
        self.message = str(message or "")
        self.update()

    def sizeHint(self):
        return QSize(520, 210)

    # ------------------------------------------------------------------ painting
    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        pal = self.palette()
        p.fillRect(self.rect(), pal.color(QPalette.Base))
        ink = pal.color(QPalette.Text)
        bw, bd, bh = self.inner
        area = self.rect().adjusted(self.MARGIN, self.MARGIN + self.TITLE + self.CAPTION,
                                    -self.MARGIN, -self.MARGIN)
        if (self.mode is None or min(bw, bd, bh) <= 0.0
                or area.width() < 60 or area.height() < 40):
            p.setPen(pal.color(QPalette.PlaceholderText))
            p.drawText(self.rect(), Qt.AlignCenter,
                       self.message or tr("Nothing to draw yet."))
            return
        # one scale for both sections, so the box keeps its shape between them
        scale = min((area.width() - self.GAP) / (bw + bd), area.height() / bh)
        wf, ws, h = (int(round(bw * scale)), int(round(bd * scale)), int(round(bh * scale)))
        left = int(round(area.left() + 0.5 * (area.width() - (wf + self.GAP + ws))))
        top = int(round(area.bottom() - h))
        self._title(p, ink)
        self._caption(p, ink, left, wf, tr("front view"))
        self._caption(p, ink, left + wf + self.GAP, ws, tr("side view"))
        self._section(p, ink, left, top, wf, h, scale, "front", bw)
        self._section(p, ink, left + wf + self.GAP, top, ws, h, scale, "side", bd)

    def _title(self, p, ink):
        """What the map is of: the trio of the note, its frequency and what is heard of it."""
        title = tr("{n}   {f} Hz   heard {h}").format(
            n=sm.trio(self.mode), f=round(_finite(self.mode.get("f"))),
            h=f"{_finite(self.mode.get('heard')):.2f}")
        p.setPen(ink)
        p.drawText(QRect(self.MARGIN, self.MARGIN, self.width() - 2 * self.MARGIN, self.TITLE),
                   Qt.AlignLeft | Qt.AlignVCenter, title)

    def _caption(self, p, ink, x, w, text):
        """The word above one section: which cut of the box it is."""
        p.setFont(self._small())
        p.setPen(ink)
        p.drawText(QRect(int(x), self.MARGIN + self.TITLE, int(w), self.CAPTION),
                   Qt.AlignCenter, text)

    def _small(self) -> QFont:
        """The font of the letters of the map: one point under the one the widget has, as on
        every other drawing of this dialog.  It is read from the widget and not from the painter,
        because the painter already carries the small font by the time the second word of a
        section is drawn."""
        font = QFont(self.font())
        font.setPointSizeF(max(6.5, float(self.font().pointSizeF()) - 1.0))
        return font

    def _section(self, p, ink, x, y, w, h, scale, plane, span):
        """One cut of the box: the pressure of the note over it, and everything that stands in it.

        `span` is the millimetres along the horizontal axis of this cut - the width on the front
        and the depth on the side - and the height is the one of the box for both of them.
        """
        sec = sm.section(self.mode, self.inner, plane, self.CELLS,
                         cut_mm=None if plane == "front" else self._cut())
        box = QRect(x, y, max(1, w), max(1, h))

        def px(u):
            return x + (u / span) * w

        def py(v):
            return y + h - (v / self.inner[2]) * h

        p.drawImage(box, self._sheet(sec["p"]).scaled(box.size(), Qt.IgnoreAspectRatio,
                                                      Qt.SmoothTransformation))
        p.setPen(QPen(QColor(self.NODE), 1.0))
        for u in sec["nodes"].get("u") or ():
            p.drawLine(QPointF(px(u), y), QPointF(px(u), y + h))
        for v in sec["nodes"].get("v") or ():
            p.drawLine(QPointF(x, py(v)), QPointF(x + w, py(v)))
        p.setPen(QPen(QColor(self.PEAK), 1.2, Qt.DashLine))
        for u in self.peaks[1 if plane == "side" else 0]:
            p.drawLine(QPointF(px(u), y), QPointF(px(u), y + h))
        for v in self.peaks[2]:
            p.drawLine(QPointF(x, py(v)), QPointF(x + w, py(v)))
        self._cone(p, px, py, plane, scale)
        self._mouth(p, px, py, plane)
        p.setPen(QPen(ink, 1.0))
        p.setBrush(Qt.NoBrush)
        p.drawRect(box)
        self._tags(p, box, px, py, plane)

    def _cut(self) -> float:
        """The x the side section is cut at: the middle of the cones of the box, and the middle
        of its width when there is no cone to take."""
        if not self.cones:
            return 0.5 * self.inner[0]
        return sum(c[0] for c in self.cones) / len(self.cones)

    def _cone(self, p, px, py, plane, scale):
        """The cone of the driver: a circle on the front and a thick line on the baffle edge of
        the side, where it stands against the front wall."""
        if not self.cones:
            return
        p.setBrush(Qt.NoBrush)
        if plane == "front":
            p.setPen(QPen(QColor(self.CONE), 1.8))
            for cx, cz, r in self.cones:
                p.drawEllipse(QRectF(px(cx - r), py(cz + r), 2 * r * scale, 2 * r * scale))
        else:
            p.setPen(QPen(QColor(self.CONE), 3.0))
            for _cx, cz, r in self.cones:
                p.drawLine(QPointF(px(0.0) + 1.5, py(cz - r)), QPointF(px(0.0) + 1.5, py(cz + r)))

    def _mouth(self, p, px, py, plane):
        """The places where the air of the box gets out: on the baffle in the front section, and
        at the depth they stand at in the side one.  A mouth in the side or in the back is not on
        the front at all, so the front leaves it out."""
        p.setPen(QPen(QColor("#ffffff"), 1.0))
        p.setBrush(QColor(self.PORT))
        for mx, my, mz in self.mouth:
            if plane == "front":
                if abs(my) > 1e-6:
                    continue
                u, v = mx, mz
            else:
                u, v = my, mz
            p.drawRect(QRectF(px(u) - 3.0, py(v) - 3.0, 6.0, 6.0))

    def _tags(self, p, box, px, py, plane):
        """The words of the map, over the thing they name."""
        if plane == "front":
            if self.cones:
                cx, cz, r = self.cones[0]
                self._tag(p, box, px(cx), py(cz - r) + 9.0, tr("cone"))
            on = [m for m in self.mouth if abs(m[1]) <= 1e-6]
            if on:
                self._tag(p, box, px(on[0][0]), py(on[0][2]) - 10.0, tr("port"))
        elif self.mouth:
            self._tag(p, box, px(self.mouth[0][1]), py(self.mouth[0][2]) - 10.0, tr("port"))

    def _tag(self, p, box, x, y, text):
        """One word of the map on the sheet it names, on a patch of white so that it reads over
        the pressure colours as well."""
        p.setFont(self._small())
        wide = p.fontMetrics().horizontalAdvance(text)
        high = p.fontMetrics().height()
        x = max(min(x - wide / 2, box.right() - wide - 1.0), box.left() + 1.0)
        y = max(min(y - high / 2, box.bottom() - high - 1.0), box.top() + 1.0)
        p.fillRect(QRect(int(x) - 2, int(y) - 1, wide + 4, high + 2), QColor(255, 255, 255, 225))
        p.setPen(QColor(self.NODE))
        p.drawText(QRect(int(x), int(y), wide, high), Qt.AlignCenter, text)

    def _sheet(self, rows) -> QImage:
        """The pressure of one section as an image of cells; the first row of the answer is the
        bottom of the box, so it comes last in the image, where the top is."""
        count = max(1, len(rows))
        wide = max([len(row) for row in rows] + [1])
        image = QImage(wide, count, QImage.Format_RGB32)
        image.fill(QColor(self.MID).rgb())
        for i, row in enumerate(rows):
            for j, value in enumerate(row):
                image.setPixel(j, count - 1 - i, self._colour(value).rgb())
        return image

    def _colour(self, value) -> QColor:
        """The colour of one cell of the map: the pressure of a note from -1 to +1 as blue, white
        and red, so that the two halves of the box are as far apart as the scale goes."""
        try:
            t = float(value)
        except (TypeError, ValueError):
            t = 0.0
        if not math.isfinite(t):
            t = 0.0
        target = QColor(self.HI if t >= 0.0 else self.LO)
        k = min(1.0, abs(t))
        return QColor(int(255 + (target.red() - 255) * k),
                      int(255 + (target.green() - 255) * k),
                      int(255 + (target.blue() - 255) * k))


class CrossoverDiagram(QWidget):
    """The wiring diagram of the crossover of a top, on the scale the panel gives it.

    ``speaker_schematic.schematic`` draws the ladder in millimetres, as the sheet that is
    engraved and stuck against the inside of the lid; this panel shows that same drawing on the
    screen, scaled to fit with its aspect kept. The wires, the symbols and the numbers are the
    paths of that drawing, so what is read here is what comes on the worksheet later.

    The curves of a cabinet stay light in every theme, like paper; a diagram is lines and letters
    and not a measurement, so this one follows the palette and reads in the dark theme too.
    """

    MARGIN = 10                                             # a little room around the diagram

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(340, 200)
        self.setSizePolicy(QSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding))
        self.drawing = None
        self.message = ""

    def set_drawing(self, drawing, message: str = ""):
        """Show a ``vector2d.Drawing``; `message` says why there is none."""
        self.drawing = drawing
        self.message = str(message or "")
        self.update()

    def sizeHint(self):
        return QSize(560, 240)

    # ------------------------------------------------------------------ painting
    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        pal = self.palette()
        p.fillRect(self.rect(), pal.color(QPalette.Base))
        area = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        bound = None if self.drawing is None else self.drawing.bounds()
        if bound is None or area.width() < 30 or area.height() < 30:
            p.setPen(pal.color(QPalette.PlaceholderText))
            p.drawText(self.rect(), Qt.AlignCenter,
                       self.message or tr("Nothing to draw yet."))
            return
        wide = max(bound[2] - bound[0], 1e-9)
        high = max(bound[3] - bound[1], 1e-9)
        scale = min(area.width() / wide, area.height() / high)
        # the corner of the drawing, not the origin of the sheet, comes in the corner of the
        # panel: the labels above the top wire lie above y = 0 and would fall off otherwise
        ox = area.left() + 0.5 * (area.width() - wide * scale) - bound[0] * scale
        oy = area.bottom() - 0.5 * (area.height() - high * scale) + bound[1] * scale
        ink = pal.color(QPalette.Text)
        p.setPen(QPen(ink, 1.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.setBrush(Qt.NoBrush)
        # the letters are filled loops, and the hole of an "0" or a "6" is a loop of its own:
        # all of them in one path with the even-odd rule, so a hole stays a hole
        letters = QPainterPath()
        letters.setFillRule(Qt.OddEvenFill)
        for path in self.drawing.paths:
            shape = self._shape_of(path, ox, oy, scale)
            if shape is None:
                continue
            if path.filled:
                letters.addPath(shape)
            else:
                p.drawPath(shape)
        letters.setFillRule(Qt.OddEvenFill)
        p.setPen(Qt.NoPen)
        p.setBrush(ink)
        p.drawPath(letters)

    @staticmethod
    def _shape_of(path, ox: float, oy: float, scale: float):
        """One path of the drawing as a Qt path, with the y of the sheet turned the other way.

        The letters of the diagram are filled loops with a hole in them - an "0" and a "6" - so
        they keep the fill rule the drawing was written with.
        """
        pts = path.pts
        if not len(pts):
            return None
        shape = QPainterPath()
        shape.setFillRule(Qt.WindingFill)
        shape.moveTo(float(ox + float(pts[0][0]) * scale), float(oy - float(pts[0][1]) * scale))
        for u, v in pts[1:]:
            shape.lineTo(float(ox + float(u) * scale), float(oy - float(v) * scale))
        if path.closed:
            shape.closeSubpath()
        return shape


class TopResponseGraph(QWidget):
    """The curves of a two-way top over the whole band, with the impedance on its own axis.

    A top plays where a sub does not, so the axis runs from 20 Hz to 20 kHz instead of the
    decade of the lumped model, and the third-octave points of ``speaker_top.response`` are
    wide enough to be seen as a line. The level of both branches together is the solid line,
    the woofer and the horn driver alone are the thin ones and the gray line is what the
    components of the drawing would do instead of the ones of the shop.

    The impedance lives in another world of numbers and comes on its own axis at the right,
    with the nominal load as a dashed line: what a top does to an amplifier is the one curve
    that has to be read in ohm. The plot stays light in every theme, like the sheet on the
    worksheet.
    """

    LEFT, TOP, RIGHT, BOTTOM = 46, 10, 46, 24     # the margins of the plot
    LO, HI = 20.0, st.FREQ_TOP                    # the band a top plays
    XTICKS = (20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0, 20000.0)
    SPL, WOOFER, DRIVER, IDEAL, Z = ("#1565c0", "#00897b", "#8e24aa", "#9aa0a6", "#ef6c00")
    RANGE_DB = 50.0                               # dB, how far under the top the axis reaches

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(340, 210)
        self.setSizePolicy(QSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding))
        self.curves = None
        self.refs = ()
        self.message = ""

    def set_curves(self, curves, message: str = "", references=()):
        """Show a response dict of ``speaker_top``; `message` says why there is nothing.

        `references` are the designs that were kept: the name, the colour and the response dict
        of every one of them, drawn thin behind this curve so that the two can be compared.
        """
        self.curves = curves
        self.refs = tuple(references or ())
        self.message = str(message or "")
        self.update()

    def sizeHint(self):
        return QSize(520, 300)

    # ------------------------------------------------------------------ painting
    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        area = self.rect().adjusted(self.LEFT, self.TOP, -self.RIGHT, -self.BOTTOM)
        if area.width() < 30 or area.height() < 30:
            return
        if self.curves is None:
            p.setPen(QColor("#666666"))
            p.drawText(self.rect(), Qt.AlignCenter, self.message or tr("Nothing to draw yet."))
            return
        try:
            freqs = np.asarray(self.curves["freqs"], dtype=float)
        except (KeyError, TypeError, ValueError):
            freqs = np.zeros(0)
        keep = np.isfinite(freqs) & (freqs > 0)
        freqs = freqs[keep]
        fs, spl = self._pair(freqs, "spl")
        _fz, z = self._pair(freqs, "impedance")
        if len(spl) < 2:
            p.setPen(QColor("#666666"))
            p.drawText(self.rect(), Qt.AlignCenter,
                       self.message or tr("Nothing to draw yet."))
            return
        refs = self._ref_curves()
        lo, hi = self._limits(spl, [self._curve(freqs, key) for key in
                                    ("spl_ideal", "woofer", "cd",
                                     "measured_woofer", "measured_cd")] + [r[3] for r in refs])
        zlo, zhi = self._z_limits(z)
        self._draw_grid(p, area, lo, hi, zlo, zhi)
        fx = float(self.curves.get("fx") or 0.0)
        if fx > 0:
            self._draw_crossover(p, area, fx)
        for key, colour, width, dashed in (
                ("spl_ideal", self.IDEAL, 1.2, True),
                ("woofer", self.WOOFER, 1.1, False),
                ("cd", self.DRIVER, 1.1, False)):
            self._draw_points(p, area, lo, hi, *self._pair(freqs, key), colour, width, dashed)
        # a curve that was measured is the same kind of line as the branch it belongs to, only
        # thinner and dashed: it is what that branch would have to play
        for key, colour in (("measured_woofer", self.WOOFER), ("measured_cd", self.DRIVER)):
            self._draw_points(p, area, lo, hi, *self._pair(freqs, key), colour, 1.0, True)
        for _name, colour, f, v in refs:
            self._draw_points(p, area, lo, hi, f, v, colour, 1.0, False)
        self._draw_points(p, area, lo, hi, fs, spl, self.SPL, 2.0, False)
        self._draw_points(p, area, lo, hi, _fz, z, self.Z, 1.4, False, zlo, zhi)
        self._draw_axes(p, area, lo, hi, zlo, zhi)
        self._draw_legend(p, area)

    def _curve(self, freqs, key, curves=None) -> np.ndarray:
        """One curve of the response as finite numbers; an impedance as its absolute value.

        Only a complex curve (the impedance) becomes its absolute value: a level in dB keeps
        its sign, or the far stopband of a branch would come back up as a high level. `curves`
        is the response dict to read: that of the top on the screen unless another is given.
        """
        try:
            values = np.asarray((self.curves if curves is None else curves)[key])
            values = (np.abs(values) if np.iscomplexobj(values) else values).astype(float)
        except (KeyError, TypeError, ValueError):
            return np.full(np.shape(freqs), np.nan)
        values = np.broadcast_to(values, np.shape(freqs)).astype(float).copy()
        values[~np.isfinite(values)] = np.nan
        return values

    def _pair(self, freqs, key, curves=None) -> tuple:
        """The frequencies and one curve, both only where the curve has a value."""
        values = self._curve(freqs, key, curves)
        keep = np.isfinite(values)
        return freqs[keep], values[keep]

    def _ref_curves(self) -> list:
        """The kept designs that have a level here: name, colour, frequencies and values.

        A reference carries a frequency grid of its own and only its summed level is drawn:
        that is the line the curve of the top on the screen is read on too.
        """
        out = []
        for name, colour, curves in self.refs:
            try:
                own = np.asarray(curves["freqs"], dtype=float)
            except (KeyError, TypeError, ValueError):
                continue
            keep = np.isfinite(own) & (own > 0)
            f, values = self._pair(own[keep], "spl", curves)
            if len(values) >= 2:
                out.append((str(name), QColor(colour), f, values))
        return out

    def _limits(self, values, others) -> tuple:
        """The vertical range of the level: every curve that is drawn, down to `RANGE_DB`.

        A branch falls far into its stopband - a horn driver is hundreds of dB down at 20 Hz -
        and an axis that followed it would squash the band that matters into a line, so the
        axis shows `RANGE_DB` under the highest level and the curves are clipped to the plot.
        """
        keep = np.isfinite(values)
        if not int(keep.sum()):
            return 0.0, 1.0
        lo, hi = float(np.min(values[keep])), float(np.max(values[keep]))
        for other in others:
            keep = np.isfinite(other)
            if int(keep.sum()):
                lo, hi = min(lo, float(np.min(other[keep]))), max(hi, float(np.max(other[keep])))
        lo = max(lo, hi - self.RANGE_DB)
        if hi <= lo:
            hi = lo + 1.0
        pad = 0.06 * (hi - lo)
        return lo - pad, hi + pad

    @staticmethod
    def _z_limits(z) -> tuple:
        """The vertical range of the impedance axis: from 0 to a little over the highest peak."""
        keep = np.isfinite(z)
        if not int(keep.sum()):
            return 0.0, 1.0
        hi = float(np.max(z[keep])) * 1.15
        return 0.0, (hi if hi > 0 else 1.0)

    def _x(self, freq: float, area) -> float:
        span = math.log10(self.HI / self.LO)
        return area.left() + area.width() * (math.log10(max(float(freq), self.LO) / self.LO)
                                             / span)

    @staticmethod
    def _y(value: float, area, lo: float, hi: float) -> float:
        return area.bottom() - area.height() * (value - lo) / (hi - lo)

    def _small(self, p) -> QFont:
        font = QFont(p.font())
        font.setPointSizeF(max(6.5, float(p.font().pointSizeF()) - 1.0))
        return font

    def _draw_grid(self, p, area, lo, hi, zlo, zhi):
        """The lines of the grid: the level on the left, the impedance on the right."""
        p.setFont(self._small(p))
        for tick in self.XTICKS:
            if not self.LO <= tick <= self.HI:
                continue
            x = round(self._x(tick, area))
            p.setPen(QPen(QColor("#e3e6ea"), 1.0))
            p.drawLine(int(x), area.top(), int(x), area.bottom())
            p.setPen(QColor("#666666"))
            p.drawText(QRect(int(x) - 22, area.bottom() + 4, 44, 14),
                       Qt.AlignHCenter | Qt.AlignTop,
                       f"{tick / 1000:g}k" if tick >= 1000 else f"{tick:g}")
        for values, left in ((self._steps(lo, hi), True), (self._steps(zlo, zhi), False)):
            for value in values:
                y = round(self._y(value, area, *(lo, hi) if left else (zlo, zhi)))
                p.setPen(QPen(QColor("#e3e6ea"), 1.0))
                p.drawLine(area.left(), int(y), area.right(), int(y))
                p.setPen(QColor(self.Z if not left else "#666666"))
                if left:
                    p.drawText(QRect(2, int(y) - 7, self.LEFT - 6, 14),
                               Qt.AlignRight | Qt.AlignVCenter, f"{value:g}")
                else:
                    p.drawText(QRect(area.right() + 4, int(y) - 7, self.RIGHT - 6, 14),
                               Qt.AlignLeft | Qt.AlignVCenter, f"{value:g}")

    @staticmethod
    def _steps(lo: float, hi: float) -> list:
        step = _nice_step(hi - lo, 4)
        out, value = [], math.ceil(lo / step) * step
        while value <= hi + 1e-9:
            out.append(value)
            value += step
        return out

    def _draw_crossover(self, p, area, fx: float):
        """Where the two branches are divided, so the dip can be read against the frequency."""
        x = round(self._x(min(max(fx, self.LO), self.HI), area))
        p.setPen(QPen(QColor("#607d8b"), 1.0, Qt.DotLine))
        p.drawLine(int(x), area.top(), int(x), area.bottom())
        p.setFont(self._small(p))
        p.setPen(QColor("#607d8b"))
        p.drawText(QRect(int(x) - 40, area.top() + 1, 80, 13),
                   Qt.AlignHCenter | Qt.AlignTop, tr("crossover"))

    def _draw_points(self, p, area, lo, hi, freqs, values, colour, width, dashed,
                     vlo=None, vhi=None):
        """One curve; a point without a value is a gap, not a line to the next one."""
        if vlo is None:
            vlo, vhi = lo, hi
        pts = [(self._x(f, area), self._y(v, area, vlo, vhi))
               for f, v in zip(np.asarray(freqs, dtype=float), np.asarray(values, dtype=float))
               if np.isfinite(v) and np.isfinite(f)]
        if len(pts) < 2:
            return
        path = QPainterPath()
        path.moveTo(*pts[0])
        for point in pts[1:]:
            path.lineTo(*point)
        p.setClipRect(area)
        p.setPen(QPen(QColor(colour), width, Qt.DashLine if dashed else Qt.SolidLine))
        p.drawPath(path)
        p.setClipping(False)

    def _draw_axes(self, p, area, lo, hi, zlo, zhi):
        """The frame of the plot and what the three axes mean."""
        p.setPen(QPen(QColor("#303030"), 1.0))
        p.drawRect(area)
        p.setFont(self._small(p))
        p.setPen(QColor("#303030"))
        p.drawText(QRect(area.left(), 0, area.width() // 2, self.TOP + 2),
                   Qt.AlignLeft | Qt.AlignBottom, tr("dB SPL"))
        p.setPen(QColor(self.Z))
        p.drawText(QRect(area.left() + area.width() // 2, 0, area.width() // 2, self.TOP + 2),
                   Qt.AlignRight | Qt.AlignBottom, tr("ohm"))
        p.setPen(QColor("#666666"))
        p.drawText(QRect(2, area.bottom() + 2, self.LEFT - 4, 16),
                   Qt.AlignLeft | Qt.AlignTop, "Hz")
        p.setPen(QColor(self.Z))
        p.drawText(QRect(area.right() + 2, area.bottom() + 2, self.RIGHT - 2, 16),
                   Qt.AlignRight | Qt.AlignTop, tr("ohm"))

    def _has_curve(self, key: str) -> bool:
        """Whether the response carries a curve here with anything on it."""
        try:
            values = np.asarray(self.curves.get(key), dtype=float)
        except (AttributeError, TypeError, ValueError):
            return False
        return bool(values.size) and bool(np.isfinite(values).any())

    def _draw_legend(self, p, area):
        """What every line is, in the corner where the curves are least in the way."""
        rows = [(tr("Total"), self.SPL), (tr("Woofer"), self.WOOFER),
                (tr("Horn driver"), self.DRIVER), (tr("Ideal values"), self.IDEAL),
                (tr("Impedance"), self.Z)]
        for key, label, colour in (("measured_woofer", tr("Measured woofer"), self.WOOFER),
                                   ("measured_cd", tr("Measured horn driver"), self.DRIVER)):
            if self._has_curve(key):
                rows.append((label, colour))
        p.setFont(self._small(p))
        x, y = area.left() + 8, area.top() + 6
        for label, colour in rows:
            p.setPen(QPen(QColor(colour), 2.0))
            p.drawLine(int(x), int(y + 5), int(x + 16), int(y + 5))
            p.setPen(QColor("#303030"))
            p.drawText(QRect(int(x + 21), int(y), 130, 13), Qt.AlignLeft | Qt.AlignVCenter,
                       label)
            y += 14


# ---------------------------------------------------------------------- the build order
#: the angle of an isometric projection: the three axes of the cabinet stand 30 degrees off
#: the horizontal, so the width runs to the right and up, the depth to the left and up and
#: the height straight up, and the cabinet is seen from its front-left corner
ISO = math.radians(30.0)
#: the sine and cosine of that angle: the two factors of the projection
ISO_C, ISO_S = math.cos(ISO), math.sin(ISO)


def iso_project(point) -> tuple:
    """The isometric projection of a point (x, y, z) in millimetres of the cabinet onto the
    screen, as (sx, sy)."""
    return ((float(point[0]) - float(point[1])) * ISO_C,
            (float(point[0]) + float(point[1])) * ISO_S + float(point[2]))


class ExplodedView(QWidget):
    """The exploded picture of one step of the build order, painted with the painter.

    The panels placed up to and including that step stand clear of one another: every one is
    drawn as an isometric projection of the bounding box of its solid - the eight corners of
    the flat of the panel, seen from the front-left corner of the cabinet, where the width
    runs to the right and up, the depth to the left and up and the height straight up. The
    boxes of the panels this step adds are filled in the accent colour and those before it
    in grey, every one with a thin dark outline, so a step reads as what it adds to the box
    that already stands.

    Like the other plots of this dialog it stays light in every theme. A kind that
    ``speaker_box.design_panels`` does not index - a horn, a bandpass box or a two-way top -
    has no panels to explode, so the widget says so instead of drawing an empty picture.
    """

    MARGIN = 14                                   # around the picture
    NEW = theme.color("switch_on")                # the panels this step adds
    OLD = theme.color("muted")                    # the panels before it
    LINE = theme.color("sheet_border")            # the outline of every box
    MIN_W, MIN_H = 320, 200                       # the picture needs room to be read

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(self.MIN_W, self.MIN_H)
        self.setSizePolicy(QSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding))
        self.solids = ()                          # (solid, colour hint) of every panel
        self.message = ""                         # why there is nothing to show

    def set_solids(self, solids, message=""):
        """Show the panels placed up to and including one step; `message` says why there is
        nothing to show."""
        self.solids = tuple(solids or ())
        self.message = str(message or "")
        self.update()

    def sizeHint(self):
        return QSize(self.MIN_W, self.MIN_H)

    # ------------------------------------------------------------------ painting
    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        pal = self.palette()
        p.fillRect(self.rect(), pal.color(QPalette.Base))
        area = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        if not self.solids or area.width() < 40 or area.height() < 30:
            p.setPen(pal.color(QPalette.PlaceholderText))
            p.drawText(self.rect(), Qt.AlignCenter,
                       self.message or tr("Nothing to draw yet."))
            return
        corners = [self._corners(solid) for solid, _hint in self.solids]
        pts = [point for box in corners for point in box]
        lo_x = min(sx for sx, _sy in pts)
        hi_x = max(sx for sx, _sy in pts)
        lo_y = min(sy for _sx, sy in pts)
        hi_y = max(sy for _sx, sy in pts)
        scale = min(area.width() / max(1.0, hi_x - lo_x), area.height() / max(1.0, hi_y - lo_y))
        left = area.left() + 0.5 * (area.width() - (hi_x - lo_x) * scale)
        bottom = area.bottom() - 0.5 * (area.height() - (hi_y - lo_y) * scale)
        # the panels farthest from the eye first, so the nearer ones are painted over them:
        # the eye looks from the front-left corner, down onto the box
        order = sorted(range(len(self.solids)),
                       key=lambda k: (-self._depth(self.solids[k][0]),
                                      float(self.solids[k][0].bounding_box()[2])))
        for k in order:
            solid, hint = self.solids[k]
            hull = self._hull(corners[k])
            poly = QPolygonF([QPointF(left + (sx - lo_x) * scale,
                                      bottom - (sy - lo_y) * scale) for sx, sy in hull])
            p.setPen(QPen(QColor(self.LINE), 1.0))
            p.setBrush(QColor(self.NEW if str(hint) == "new" else self.OLD))
            p.drawPolygon(poly)

    @staticmethod
    def _depth(solid) -> float:
        """How far the middle of `solid` lies from the eye, along the line of sight of
        `iso_project`: the larger, the earlier it is painted."""
        b = [float(v) for v in solid.bounding_box()]
        return 0.5 * (b[1] + b[4]) - 0.5 * (b[0] + b[3])

    @staticmethod
    def _hull(points) -> list:
        """The outline of a set of projected points (monotone chain), counter clockwise: the
        silhouette of one panel in the picture."""
        pts = sorted(set((round(x, 6), round(y, 6)) for x, y in points))
        if len(pts) < 3:
            return pts

        def cross(o, a, b):
            return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
        lower, upper = [], []
        for q in pts:
            while len(lower) >= 2 and cross(lower[-2], lower[-1], q) <= 0:
                lower.pop()
            lower.append(q)
        for q in reversed(pts):
            while len(upper) >= 2 and cross(upper[-2], upper[-1], q) <= 0:
                upper.pop()
            upper.append(q)
        return lower[:-1] + upper[:-1]

    @staticmethod
    def _corners(solid) -> list:
        """The eight corners of the bounding box of `solid`, projected, as (sx, sy) pairs."""
        bbox = tuple(float(v) for v in solid.bounding_box())
        lo = (bbox[0], bbox[1], bbox[2])
        hi = (bbox[3], bbox[4], bbox[5])
        pts = [(lo[0], lo[1], lo[2]), (hi[0], lo[1], lo[2]), (lo[0], hi[1], lo[2]),
               (hi[0], hi[1], lo[2]), (lo[0], lo[1], hi[2]), (hi[0], lo[1], hi[2]),
               (lo[0], hi[1], hi[2]), (hi[0], hi[1], hi[2])]
        return [iso_project(point) for point in pts]


# ---------------------------------------------------------------------- a driver
#: the words the number fields of a driver are shown with
DRIVER_FIELDS = (("size_inch", tr("Size"), 1.0, 40.0, 0.5, ' "'),
                 ("fs", tr("Fs"), 0.0, 1000.0, 1.0, " Hz"),
                 ("qts", tr("Qts"), 0.0, 50.0, 0.01, ""),
                 ("qes", tr("Qes"), 0.0, 50.0, 0.01, ""),
                 ("qms", tr("Qms"), 0.0, 100.0, 0.1, ""),
                 ("vas", tr("Vas"), 0.0, 5000.0, 1.0, " l"),
                 ("sd", tr("Sd"), 0.0, 10000.0, 10.0, " cm2"),
                 ("xmax", tr("Xmax"), 0.0, 100.0, 0.5, " mm"),
                 ("re", tr("Re"), 0.0, 200.0, 0.1, " ohm"),
                 ("le", tr("Le"), 0.0, 50.0, 0.1, " mH"),
                 ("pe", tr("Power"), 0.0, 20000.0, 50.0, " W"),
                 ("spl", tr("Sensitivity"), 0.0, 130.0, 0.5, " dB"),
                 ("mms", tr("Mms"), 0.0, 5000.0, 1.0, " g"),
                 ("cms", tr("Cms"), 0.0, 20.0, 0.001, " mm/N"),
                 ("bl", tr("Bl"), 0.0, 100.0, 0.1, " T m"),
                 ("cutout", tr("Cutout"), 0.0, 1000.0, 1.0, " mm"),
                 ("frame", tr("Frame"), 0.0, 1200.0, 1.0, " mm"),
                 ("depth", tr("Mounting depth"), 0.0, 800.0, 1.0, " mm"),
                 ("bolt_circle", tr("Bolt circle"), 0.0, 1200.0, 1.0, " mm"),
                 ("bolt_d", tr("Bolt"), 0.0, 30.0, 0.5, " mm"),
                 ("displacement", tr("Displacement"), 0.0, 200.0, 0.1, " l"))

#: the fields of which the number needs more decimals than the step suggests: a compliance is
#: a few thousandths of a mm/N
DRIVER_DECIMALS = {"cms": 4}

#: the fields Volura can work out from the rest of the data, with the unit it says so in
DERIVED_UNITS = {"mms": "g", "cms": "mm/N", "bl": "T m"}


class DriverEditDialog(QDialog):
    """One driver of the user: the Thiele-Small data of the datasheet and the sizes.

    Nothing is refused here: a sheet that gives only Qts is perfectly usable, so
    ``speaker_drivers.validate`` only says what could not be checked. A name is what is
    needed to keep a driver, so without one there is nothing to accept. Beside Mms, Cms and Bl
    the dialog shows in gray what the rest of the data amount to, so a sheet that does not give
    them is still filled in completely.
    """

    def __init__(self, parent, driver: Driver | None = None):
        super().__init__(parent)
        was = driver or Driver()
        self.setWindowTitle(tr("Driver"))
        self.resize(420, 560)
        outer = QVBoxLayout(self)
        area = QScrollArea()
        area.setWidgetResizable(True)
        inner = QWidget()
        lay = QFormLayout(inner)
        area.setWidget(inner)
        self.name = QLineEdit(was.name)
        self.name.setToolTip(tr("What you call this driver; two drivers cannot have the "
                                "same name"))
        self.brand = QLineEdit(was.brand)
        self.brand.setToolTip(tr("The manufacturer of the driver"))
        self.kind = QComboBox()
        for key, label in DRIVER_KINDS:
            self.kind.addItem(label, key)
        self.kind.setCurrentIndex(max(0, self.kind.findData(was.kind)))
        self.kind.setToolTip(tr("A subwoofer is designed to go low; a midrange driver only "
                                "works in a box that is tuned far above its own resonance"))
        self.source = QLineEdit(was.source)
        self.source.setToolTip(tr("Which datasheet the numbers came from, so you know later "
                                  "where they are from"))
        self.bolts = QSpinBox()
        self.bolts.setRange(0, 16)
        self.bolts.setValue(int(was.bolts))
        self.bolts.setToolTip(tr("How many screws hold the driver; 0 leaves their holes out"))
        self.boxes = {}
        self.hints = {}
        for field, _label, lo, hi, step, suffix in DRIVER_FIELDS:
            box = QDoubleSpinBox()
            box.setRange(lo, hi)
            box.setDecimals(DRIVER_DECIMALS.get(field, 2 if step < 1 else 1))
            box.setSingleStep(step)
            box.setSuffix(suffix)
            box.setValue(float(getattr(was, field)))
            box.valueChanged.connect(self._check)
            self.boxes[field] = box
            if field in DERIVED_UNITS:
                hint = note("")
                hint.setEnabled(False)      # gray: what Volura works out is not to type
                self.hints[field] = hint
        self.bolts.valueChanged.connect(self._check)
        lay.addRow(tr("Name"), self.name)
        lay.addRow(tr("Brand"), self.brand)
        lay.addRow(tr("Kind"), self.kind)
        for field, label, _lo, _hi, _step, _suffix in DRIVER_FIELDS:
            hint = self.hints.get(field)
            if hint is None:
                lay.addRow(label, self.boxes[field])
                continue
            line = QHBoxLayout()
            line.setContentsMargins(0, 0, 0, 0)
            line.addWidget(self.boxes[field], 1)
            line.addWidget(hint)
            lay.addRow(label, line)
        lay.addRow(tr("Bolt holes"), self.bolts)
        lay.addRow(tr("Datasheet"), self.source)
        outer.addWidget(area, 1)
        self.checks = note("")
        self.checks.setWordWrap(True)
        outer.addWidget(self.checks)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        outer.addWidget(bb)
        self._ok = bb.button(QDialogButtonBox.Ok)
        self.name.textChanged.connect(self._check)
        self._check()

    def driver(self) -> Driver:
        """What stands in the fields."""
        return Driver(name=self.name.text().strip(), brand=self.brand.text().strip(),
                      kind=str(self.kind.currentData() or "sub"),
                      bolts=int(self.bolts.value()), source=self.source.text().strip(),
                      **{field: box.value() for field, box in self.boxes.items()})

    def _check(self, *_args):
        """What the data say: the warnings of speaker_drivers, and an OK that wants a name."""
        driver = self.driver()
        warns = [w for w in validate(driver) if w != tr("The driver has no name.")]
        self.checks.setText(" ".join(warns))
        self._show_derived(driver)
        self._ok.setEnabled(bool(driver.name.strip()))

    def _show_derived(self, driver: Driver):
        """Beside every field of the datasheet that is still empty, what the rest amounts to."""
        here = derived_parameters(driver)
        for field, hint in self.hints.items():
            value = getattr(here, field)
            if getattr(driver, field) > 0 or value <= 0 or not math.isfinite(value):
                hint.setText("")
                continue
            hint.setText(tr("{value} {unit} from the rest of the data").format(
                value=f"{value:.{self.boxes[field].decimals()}f}", unit=DERIVED_UNITS[field]))


#: the EBP below which a driver is only good in a sealed box or a horn, and the value above
#: which it asks for a vent
EBP_LOW, EBP_HIGH = 50.0, 100.0


def ebp_note(driver: Driver) -> str:
    """One line about the EBP of a driver and the box it asks for; "" when there is nothing.

    The EBP is fs / Qes, the product of frequency and bandwidth the makers of the seventies used
    to sort drivers with. A low EBP means a strong motor on a stiff suspension: such a driver is
    easy to damp in a closed box and sits well in a horn, but in a vent it has too little
    damping of its own. A high EBP is the other way round and wants the vent. A sheet without
    Qes is helped out with its Qts, which is nearly the same for a driver whose Qms is high; the
    line then says that the figure is an estimate.
    """
    qes, estimate = driver.qes, False
    if qes <= 0:
        qes, estimate = driver.qts, True
    if driver.fs <= 0 or qes <= 0:
        return ""
    ebp = driver.fs / qes
    if ebp < EBP_LOW:
        box = tr("a sealed box or a horn")
    elif ebp <= EBP_HIGH:
        box = tr("sealed as well as vented")
    else:
        box = tr("a vented box")
    if estimate:
        return tr("EBP {ebp}, taken from Qts so an estimate: this driver suits {box}.").format(
            ebp=f"{ebp:.1f}", box=box)
    return tr("EBP {ebp}: this driver suits {box}.").format(ebp=f"{ebp:.1f}", box=box)


#: the words the number fields of a compression driver are shown with
CD_FIELDS = (("exit_mm", tr("Throat exit"), 0.0, 200.0, 0.1, " mm"),
             ("re", tr("Voice coil"), 0.0, 100.0, 0.1, " ohm"),
             ("le", tr("Inductance"), 0.0, 50.0, 0.01, " mH"),
             ("fs", tr("Resonance"), 0.0, 20000.0, 10.0, " Hz"),
             ("sens", tr("Sensitivity"), 0.0, 130.0, 0.5, " dB"),
             ("f_min", tr("Lowest crossover"), 0.0, 20000.0, 10.0, " Hz"),
             ("f_top", tr("Response falls"), 0.0, 40000.0, 100.0, " Hz"),
             ("power", tr("Power"), 0.0, 2000.0, 5.0, " W"),
             ("bolt_circle", tr("Bolt circle"), 0.0, 400.0, 0.1, " mm"),
             ("bolt_d", tr("Bolt"), 0.0, 30.0, 0.5, " mm"),
             ("body_d", tr("Body"), 0.0, 400.0, 1.0, " mm"),
             ("depth", tr("Mounting depth"), 0.0, 400.0, 1.0, " mm"))


def cd_problems(cd: CompressionDriver) -> list:
    """What a horn driver cannot do without: what is missing from the data of the fields."""
    out = []
    if cd.exit_mm <= 0:
        out.append(tr("The waveguide is built round the throat of the driver, so fill in the "
                      "diameter of its exit."))
    if cd.re <= 0:
        out.append(tr("Without the resistance of the coil the crossover cannot be worked "
                      "out."))
    if cd.sens <= 0:
        out.append(tr("Without the sensitivity of the driver Volura cannot say how much the "
                      "pad has to take away."))
    return out


class CompressionDriverEditDialog(QDialog):
    """One horn driver of the user: what a waveguide and a crossover ask for.

    Like the dialog of a woofer nothing is refused here: a datasheet that gives only the exit
    and the coil is usable, and what is missing is only written under the fields. A name is
    what is needed to keep a driver, so without one there is nothing to accept.
    """

    def __init__(self, parent, driver: CompressionDriver | None = None):
        super().__init__(parent)
        was = driver or CompressionDriver()
        self.setWindowTitle(tr("Horn driver"))
        self.resize(420, 520)
        outer = QVBoxLayout(self)
        area = QScrollArea()
        area.setWidgetResizable(True)
        inner = QWidget()
        lay = QFormLayout(inner)
        area.setWidget(inner)
        self.name = QLineEdit(was.name)
        self.name.setToolTip(tr("What you call this horn driver; two drivers cannot have the "
                               "same name"))
        self.brand = QLineEdit(was.brand)
        self.brand.setToolTip(tr("The manufacturer of the driver"))
        self.bolts = QSpinBox()
        self.bolts.setRange(0, 16)
        self.bolts.setValue(int(was.bolts))
        self.bolts.setToolTip(tr("How many screws hold the flange; 0 leaves their holes out"))
        self.boxes = {}
        for field, _label, lo, hi, step, suffix in CD_FIELDS:
            box = QDoubleSpinBox()
            box.setRange(lo, hi)
            box.setDecimals(2 if step < 1 else 1)
            box.setSingleStep(step)
            box.setSuffix(suffix)
            box.setValue(float(getattr(was, field)))
            box.valueChanged.connect(self._check)
            self.boxes[field] = box
        lay.addRow(tr("Name"), self.name)
        lay.addRow(tr("Brand"), self.brand)
        for field, label, _lo, _hi, _step, _suffix in CD_FIELDS:
            lay.addRow(label, self.boxes[field])
        lay.addRow(tr("Bolt holes"), self.bolts)
        outer.addWidget(area, 1)
        self.checks = note("")
        self.checks.setWordWrap(True)
        outer.addWidget(self.checks)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        outer.addWidget(bb)
        self._ok = bb.button(QDialogButtonBox.Ok)
        self.name.textChanged.connect(self._check)
        self._check()

    def driver(self) -> CompressionDriver:
        """What stands in the fields."""
        return CompressionDriver(name=self.name.text().strip(),
                                 brand=self.brand.text().strip(),
                                 bolts=int(self.bolts.value()),
                                 **{field: box.value() for field, box in self.boxes.items()})

    def _check(self, *_args):
        """What is still missing from the data, and an OK that wants a name."""
        self.checks.setText(" ".join(cd_problems(self.driver())))
        self._ok.setEnabled(bool(self.name.text().strip()))


#: the words the number fields of a passive radiator are shown with
RAD_FIELDS = (("size_inch", tr("Size"), 0.0, 40.0, 0.5, " inch"),
              ("sd", tr("Radiator area"), 0.0, 50000.0, 10.0, " cm2"),
              ("mms", tr("Moving mass"), 0.0, 5000.0, 5.0, " g"),
              ("vas", tr("Vas"), 0.0, 2000.0, 5.0, " l"),
              ("qms", tr("Qms"), 0.0, 50.0, 0.5, ""),
              ("xmax", tr("Xmax"), 0.0, 100.0, 0.5, " mm"),
              ("fs", tr("Resonance"), 0.0, 500.0, 1.0, " Hz"),
              ("cutout", tr("Radiator cutout"), 0.0, 600.0, 1.0, " mm"),
              ("frame", tr("Radiator frame"), 0.0, 700.0, 1.0, " mm"),
              ("depth", tr("Radiator depth"), 0.0, 400.0, 1.0, " mm"),
              ("bolt_circle", tr("Radiator bolt circle"), 0.0, 700.0, 1.0, " mm"),
              ("bolt_d", tr("Radiator bolt"), 0.0, 30.0, 0.5, " mm"))


class RadiatorEditDialog(QDialog):
    """One radiator of the user: what the datasheet gives and what the saw has to cut.

    Nothing is refused here: a unit of which only the mass and the area are known still designs
    a box, so ``radiator_problems`` only says what could not be checked. Beside the resonance the
    dialog shows in gray the one the mass and the suspension give, because a maker of radiators
    rarely prints a resonance at all.
    """

    def __init__(self, parent, radiator: PassiveRadiator | None = None):
        super().__init__(parent)
        was = radiator or PassiveRadiator()
        self.setWindowTitle(tr("Radiator"))
        self.resize(420, 560)
        outer = QVBoxLayout(self)
        area = QScrollArea()
        area.setWidgetResizable(True)
        inner = QWidget()
        lay = QFormLayout(inner)
        area.setWidget(inner)
        self.name = QLineEdit(was.name)
        self.name.setToolTip(tr("What you call this radiator; two radiators cannot have the "
                                "same name"))
        self.brand = QLineEdit(was.brand)
        self.brand.setToolTip(tr("The manufacturer of the radiator"))
        self.source = QLineEdit(was.source)
        self.source.setToolTip(tr("Which datasheet the numbers came from, so you know later "
                                  "where they are from"))
        self.bolts = QSpinBox()
        self.bolts.setRange(0, 16)
        self.bolts.setValue(int(was.bolts))
        self.bolts.setToolTip(tr("How many screws hold the radiator; 0 leaves their holes out"))
        self.boxes = {}
        for field, _label, lo, hi, step, suffix in RAD_FIELDS:
            box = QDoubleSpinBox()
            box.setRange(lo, hi)
            box.setDecimals(2 if step < 1 else 1)
            box.setSingleStep(step)
            box.setSuffix(suffix)
            box.setValue(float(getattr(was, field)))
            box.valueChanged.connect(self._check)
            self.boxes[field] = box
        self.hint = note("")
        self.hint.setEnabled(False)     # gray: what Volura works out is not to type
        self.bolts.valueChanged.connect(self._check)
        lay.addRow(tr("Name"), self.name)
        lay.addRow(tr("Brand"), self.brand)
        for field, label, _lo, _hi, _step, _suffix in RAD_FIELDS:
            if field != "fs":
                lay.addRow(label, self.boxes[field])
                continue
            line = QHBoxLayout()
            line.setContentsMargins(0, 0, 0, 0)
            line.addWidget(self.boxes[field], 1)
            line.addWidget(self.hint)
            lay.addRow(label, line)
        lay.addRow(tr("Bolt holes"), self.bolts)
        lay.addRow(tr("Datasheet"), self.source)
        outer.addWidget(area, 1)
        self.checks = note("")
        self.checks.setWordWrap(True)
        outer.addWidget(self.checks)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        outer.addWidget(bb)
        self._ok = bb.button(QDialogButtonBox.Ok)
        self.name.textChanged.connect(self._check)
        self._check()

    def radiator(self) -> PassiveRadiator:
        """What stands in the fields."""
        return PassiveRadiator(name=self.name.text().strip(),
                               brand=self.brand.text().strip(),
                               bolts=int(self.bolts.value()),
                               source=self.source.text().strip(),
                               **{field: box.value() for field, box in self.boxes.items()})

    def _check(self, *_args):
        """What the data say: the warnings of speaker_drivers, and an OK that wants a name."""
        radiator = self.radiator()
        warns = [w for w in radiator_problems(radiator) if w != tr("The radiator has no name.")]
        self.checks.setText(" ".join(warns))
        check = computed_radiator_fs(radiator)
        if radiator.fs > 0 or check <= 0 or not math.isfinite(check):
            self.hint.setText("")
        else:
            self.hint.setText(tr("{value} {unit} from the rest of the data").format(
                value=f"{check:.1f}", unit="Hz"))
        self._ok.setEnabled(bool(radiator.name.strip()))


#: the target Qtc of a sealed box the dialog offers as a quick choice, with what each one does
#: to the low end: 0.707 is the flattest response that still goes deep, the others trade damping
#: for depth or the other way round
QTC_PRESETS = ((0.5, tr("no overshoot")),
               (0.577, tr("Bessel")),
               (0.707, tr("Butterworth")),
               (1.0, tr("a little deeper, with a small peak")))


# ---------------------------------------------------------------------- the dialog

class DspPage(QWidget):
    """The chain of blocks between the signal and the amplifier of a box.

    A cabinet of part 1 takes one signal, and more and more often what shapes it is not a
    crossover of coils and capacitors but the DSP in front of the amplifier: a chain of blocks
    that ``speaker_dsp`` knows as an analog prototype and as the biquads that prototype becomes.
    The list at the left is that chain, the block on top the first the signal goes through; the
    fields at the right are those of the block that is picked, and only those, because a
    polarity flip needs no number at all and a filter needs the family and the order it is
    wound in.

    The tick before a block is its on/off: a block that is off keeps its place in the chain and
    every number it holds and only stays out of what is computed, which is how one setting is
    tried against another without typing it again. The three buttons write the chain that is on
    out as a text file, at the rate that stands next to them: for a miniDSP, for Equalizer APO,
    or plain biquads for everything else.
    """

    def __init__(self, dlg):
        super().__init__()
        self.dlg = dlg
        self._blocks = []
        self._shown = ()
        self._sync = False
        # the chain above its fields: the page is as narrow as the other pages of the dialog,
        # and side by side the export buttons were cut off
        lay = QVBoxLayout(self)
        lay.addLayout(self._chain_side(), 1)
        lay.addLayout(self._field_side())

    # ------------------------------------------------------------------ the chain
    def _chain_side(self) -> QVBoxLayout:
        col = QVBoxLayout()
        self.block_list = QListWidget()
        self.block_list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.block_list.setToolTip(tr("The chain the signal goes through, the first block on "
                                      "top; the tick says that block is on"))
        self.block_list.currentRowChanged.connect(self._picked)
        self.block_list.itemChanged.connect(self._ticked)
        self.block_list.setMinimumHeight(110)
        col.addWidget(self.block_list, 1)
        self.kind = QComboBox()
        for kind in sdsp.BLOCK_KINDS:
            self.kind.addItem(DSP_LABELS[kind], kind)
        self.kind.setToolTip(tr("The kind of block to put behind the chain"))
        self.b_add = QPushButton(tr("Add"))
        self.b_add.clicked.connect(lambda checked=False: self.add_block(
            str(self.kind.currentData())))
        self.b_remove = QPushButton(tr("Remove"))
        self.b_remove.clicked.connect(lambda checked=False: self.remove(self.row()))
        self.b_up = QPushButton(tr("Up"))
        self.b_up.clicked.connect(lambda checked=False: self.move(self.row(), -1))
        self.b_down = QPushButton(tr("Down"))
        self.b_down.clicked.connect(lambda checked=False: self.move(self.row(), 1))
        row = QHBoxLayout()
        row.addWidget(self.kind, 1)
        row.addWidget(self.b_add)
        col.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(self.b_remove)
        row.addStretch(1)
        row.addWidget(self.b_up)
        row.addWidget(self.b_down)
        col.addLayout(row)
        return col

    def _field_side(self) -> QVBoxLayout:
        col = QVBoxLayout()
        form = QFormLayout()
        self.fields, self.labels = {}, {}
        for name in DSP_FIELD_ORDER:
            self.labels[name] = QLabel(DSP_FIELD_LABELS[name])
            self.fields[name] = self._field(name)
            form.addRow(self.labels[name], self.fields[name])
        self.b_from_box = QPushButton(tr("From the box"))
        self.b_from_box.setToolTip(tr("The resonance and the Q of the sealed box of the fields, "
                                      "which is the pole pair a Linkwitz transform takes out"))
        self.b_from_box.clicked.connect(self._from_box)
        form.addRow(QLabel(""), self.b_from_box)
        col.addLayout(form)
        col.addWidget(note(tr("The blocks are worked out as analog prototypes; the exports "
                              "write the biquads they become at the rate below.")))
        row = QHBoxLayout()
        self.fs = QComboBox()
        for rate in sdsp.SAMPLE_RATES:
            self.fs.addItem(tr("{rate} kHz").format(rate=f"{rate / 1000.0:g}"), rate)
        self.fs.setCurrentIndex(max(0, self.fs.findData(sdsp.DEFAULT_FS)))
        self.fs.setToolTip(tr("The sample rate the biquads of the exports are worked out for; "
                              "the file says which rate it was"))
        self.fs.currentIndexChanged.connect(self._rate_changed)
        row.addWidget(QLabel(tr("Sample rate")))
        row.addWidget(self.fs, 1)
        col.addLayout(row)
        row = QHBoxLayout()
        for name in sdsp.EXPORTS:
            button = QPushButton(DSP_EXPORT_NAMES[name])
            button.setToolTip(tr("Write the blocks that are on as {what}").format(
                what=DSP_EXPORTS[name]))
            button.clicked.connect(lambda checked=False, what=name: self._export(what))
            setattr(self, f"b_export_{name}", button)
            row.addWidget(button)
        col.addLayout(row)
        self.export_note = note("")
        col.addWidget(self.export_note)
        return col

    def _field(self, name: str):
        """One number box or one combo, with the range that belongs to the field."""
        if name in DSP_SPINS:
            value, lo, hi, decimals, suffix = DSP_SPINS[name]
            box = QDoubleSpinBox()
            box.setDecimals(decimals)
            box.setRange(lo, hi)
            box.setSingleStep(0.1 if name in ("q", "q0") else 1.0)
            box.setSuffix(suffix)
            box.setValue(float(value))
            box.valueChanged.connect(self._typed)
        else:
            box = QComboBox()
            if name == "type":
                for family in sdsp.FILTER_TYPES:
                    box.addItem(DSP_TYPES[family], family)
            else:
                for order in sdsp.FILTER_ORDERS:
                    box.addItem(f"{order} ({6 * order} dB/oct)", order)
            box.currentIndexChanged.connect(self._typed)
        return box

    # ------------------------------------------------------------------ what stands where
    def blocks(self) -> list:
        """The blocks of the page as the design wants them, the ones that are switched off
        included: plain dicts of the kind ``speaker_dsp`` works with, copied so that nobody
        changes the page behind its back."""
        return [dict(block) for block in self._blocks]

    def chain(self) -> tuple:
        """The blocks the cabinet really works with: those that are on and can be worked out."""
        return tuple(dict(block) for block in self._blocks
                     if block.get("enabled", True) and sdsp.usable(block))

    def shown(self) -> tuple:
        """The fields that stand in the page now, in the order in which they come."""
        return self._shown

    def field(self, name: str):
        """The widget of one field, also when it is hidden: a test and a tooltip both want it."""
        return self.fields[name]

    def row(self) -> int:
        """The block the fields are about; -1 when there is no block at all."""
        return int(self.block_list.currentRow())

    def select(self, row: int):
        self.block_list.setCurrentRow(row)

    def sample_rate(self) -> float:
        """The rate the biquads of the exports are worked out for."""
        return float(self.fs.currentData() or sdsp.DEFAULT_FS)

    def set_sample_rate(self, fs: float):
        row = self.fs.findData(float(fs))
        if row >= 0:
            self.fs.setCurrentIndex(row)

    def set_blocks(self, blocks):
        """The chain of another time, back in the page: what the setting kept."""
        self._sync = True
        try:
            self._blocks = [dict(block) for block in (blocks or ()) if isinstance(block, dict)]
            self._rebuild()
        finally:
            self._sync = False
        if self._blocks:
            self.select(0)
        self.refresh()        # the fields and the buttons of a chain that came in whole

    def add_block(self, kind: str, values: dict = None):
        """One block behind the chain, with the numbers its kind starts with and the ones the
        hand brought along."""
        if kind not in sdsp.BLOCK_KINDS:
            return
        block = dict(DSP_BLOCKS.get(kind, {}))
        block.update({key: value for key, value in (values or {}).items()
                      if key in DSP_FIELD_ORDER})
        block["kind"], block["enabled"] = kind, True
        self._blocks.append(block)
        self._sync = True
        try:
            self._rebuild()
        finally:
            self._sync = False
        self.select(len(self._blocks) - 1)
        self.dlg._changed()

    def remove(self, row: int):
        """One block away; the hand may press Remove on a list that is already empty."""
        if not 0 <= row < len(self._blocks):
            return
        del self._blocks[row]
        self._sync = True
        try:
            self._rebuild()
        finally:
            self._sync = False
        if self._blocks:
            self.select(min(row, len(self._blocks) - 1))
        self._load(self.row())
        self.dlg._changed()

    def move(self, row: int, delta: int):
        """One block nearer the top or the bottom of the chain. The order is what the signal
        goes through, and the first block cannot go up."""
        if not 0 <= row < len(self._blocks):
            return
        where = max(0, min(len(self._blocks) - 1, row + delta))
        if where == row:
            return
        self._blocks[row], self._blocks[where] = self._blocks[where], self._blocks[row]
        self._sync = True
        try:
            self._rebuild()
        finally:
            self._sync = False
        self.select(where)
        self.dlg._changed()

    def set_enabled(self, row: int, on: bool):
        """The tick of one block: off means out of the chain, with place and numbers kept."""
        if not 0 <= row < len(self._blocks):
            return
        self._blocks[row]["enabled"] = bool(on)
        item = self.block_list.item(row)
        if item is not None:
            self._sync = True
            try:
                item.setCheckState(Qt.Checked if on else Qt.Unchecked)
            finally:
                self._sync = False
        self.dlg._changed()

    def refresh(self):
        """What the cabinet of the fields allows this page: the button of the transform wants a
        sealed box of its own, and there is nothing to export from a chain without blocks."""
        row = self.row()
        self._show_fields(str(self._blocks[row].get("kind", ""))
                          if 0 <= row < len(self._blocks) else "")
        on = bool(self.chain())
        for name in sdsp.EXPORTS:
            getattr(self, f"b_export_{name}").setEnabled(on)

    # ------------------------------------------------------------------ the page itself
    def _rebuild(self):
        """The list, as the blocks stand now: the line of every block and its tick."""
        row = self.row()
        self.block_list.clear()
        for block in self._blocks:
            item = QListWidgetItem(block_text(block))
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if block.get("enabled", True) else Qt.Unchecked)
            item.setToolTip(tr("Switch this block off to hear the chain without it"))
            self.block_list.addItem(item)
        self.select(min(max(0, row), len(self._blocks) - 1))

    def _show_fields(self, kind: str):
        """Only the fields the kind of this block uses, and the button of the transform only
        for a transform that stands next to a sealed box."""
        self._shown = tuple(DSP_FIELDS.get(kind, ()))
        for name in DSP_FIELD_ORDER:
            open_for = name in self._shown
            self.labels[name].setVisible(open_for)
            self.fields[name].setVisible(open_for)
            self.fields[name].setEnabled(open_for)
        pair = self.dlg.dsp_box_pair() if kind == "lt" else None
        self.b_from_box.setVisible(pair is not None)
        self.b_from_box.setEnabled(pair is not None)

    def _load(self, row: int):
        """The numbers of one block in the fields."""
        block = self._blocks[row] if 0 <= row < len(self._blocks) else None
        self._show_fields(str(block.get("kind", "")) if block else "")
        self._sync = True
        try:
            for name in DSP_FIELD_ORDER:
                box = self.fields[name]
                if name in DSP_SPINS:
                    box.setValue(float((block or {}).get(name, DSP_SPINS[name][0])))
                else:
                    box.setCurrentIndex(max(0, box.findData((block or {}).get(name))))
        finally:
            self._sync = False

    def _commit(self):
        """What stands in the fields back into the block they are about."""
        row = self.row()
        if not 0 <= row < len(self._blocks):
            return
        block = self._blocks[row]
        for name in DSP_FIELDS.get(str(block.get("kind", "")), ()):
            box = self.fields[name]
            block[name] = box.value() if name in DSP_SPINS else box.currentData()
        item = self.block_list.item(row)
        if item is not None:
            item.setText(block_text(block))

    def _picked(self, row: int):
        self._load(row)

    def _typed(self, *_args):
        if self._sync:
            return
        self._commit()
        self.dlg._changed()

    def _ticked(self, item):
        row = self.block_list.row(item)
        if self._sync or not 0 <= row < len(self._blocks):
            return
        self._blocks[row]["enabled"] = item.checkState() == Qt.Checked
        self.dlg._changed()

    def _rate_changed(self, *_args):
        if not self._sync:
            self.dlg._changed()

    def _from_box(self):
        """The pole pair of the sealed box into the transform: those two numbers are exactly
        what a Linkwitz transform divides out, so the hand does not have to look them up."""
        row = self.row()
        if not 0 <= row < len(self._blocks) or self._blocks[row]["kind"] != "lt":
            return
        pair = self.dlg.dsp_box_pair()
        if pair is None:
            return
        self._sync = True
        try:
            for name, value in (("f0", pair[0]), ("q0", pair[1])):
                self.fields[name].setValue(value)
                self._blocks[row][name] = float(self.fields[name].value())
            item = self.block_list.item(row)
            if item is not None:
                item.setText(block_text(self._blocks[row]))
        finally:
            self._sync = False
        self.dlg._changed()

    def _export(self, fmt: str):
        """The chain as a text file for a DSP: the hand picks where it goes, and the file says
        at which rate the biquads were worked out."""
        chain = self.chain()
        if not chain:
            return
        path, _chosen = QFileDialog.getSaveFileName(
            self, tr("Save the DSP chain"), f"volura-dsp-{fmt}.txt",
            tr("Text files (*.txt)"))
        if not path:
            return
        try:
            text = sdsp.export(chain, fmt, self.sample_rate())
            Path(path).write_text(text, encoding="utf-8")
        except (OSError, ValueError) as e:            # a block over the Nyquist frequency, a
            self.export_note.setText(str(e))         # disk that is not there: a note, no crash
            return
        self.export_note.setText(tr("{n} blocks are written to {file}, at {rate}.").format(
            n=len(chain), file=Path(path).name, rate=f"{self.sample_rate():g} Hz"))


#: the fields of the hardware dialog: the default and the lower and upper bound, the sizes in
#: millimetres and the counts as whole numbers
HW_RANGES = {"corners": (8.0, 0.0, 8.0), "edge": (40.0, 10.0, 300.0), "wall": (3.0, 1.0, 10.0),
             "feet": (4.0, 0.0, 8.0), "foot_d": (40.0, 10.0, 300.0), "foot_h": (12.0, 2.0, 100.0),
             "cups": (2.0, 0.0, 4.0), "cup_w": (120.0, 10.0, 300.0), "cup_h": (80.0, 10.0, 300.0),
             "cup_d": (40.0, 2.0, 100.0), "grille": (0.0, 0.0, 1.0),
             "grille_bar": (20.0, 5.0, 60.0), "grille_t": (8.0, 3.0, 30.0)}


def hardware_options() -> dict:
    """The last hardware values from the settings, with the defaults where nothing stands."""
    q = qsettings()
    out = {}
    for key, (default, _lo, _hi) in HW_RANGES.items():
        try:
            out[key] = float(q.value(SETTING + "hw_" + key, default))
        except (TypeError, ValueError):
            out[key] = default
    return out


class CabinetHardwareDialog(QDialog):
    """"Print hardware…" of the cabinet dialog: how much hardware, and how big.

    A small window over the fields of the cabinet dialog: the counts run from 0 to 8 and the
    handle cups from 0 to 4, the leg of a corner protector is the edge of the box corner that it
    caps, a foot is the puck that the cabinet stands on, and a handle cup is the recessed handle
    that sits in a hole sawn in a side panel - under its fields the dialog says the size of that
    hole - and a grille frame is the frame the acoustic cloth is stretched over, split into pieces
    that fit the bed and sized to the front of the cabinet. The values come back from the
    settings under the ``speaker_`` prefix, so they stay with the choices of the cabinet dialog
    itself.
    """

    def __init__(self, parent=None, design=None, bed=None):
        super().__init__(parent)
        self.cabinet_design = design
        self._bed = (220.0, 220.0) if bed is None else (float(bed[0]), float(bed[1]))
        o = hardware_options()
        self.setWindowTitle(tr("Print cabinet hardware"))
        form = QFormLayout()
        self.corners = QSpinBox()
        self.corners.setRange(int(HW_RANGES["corners"][1]), int(HW_RANGES["corners"][2]))
        self.corners.setValue(int(o["corners"]))
        self.corners.setToolTip(tr("How many corner protectors to print, up to eight"))
        self.edge = self._mm("edge", o["edge"])
        self.edge.setToolTip(tr("The edge of the box corner that the protector caps"))
        self.wall = self._mm("wall", o["wall"])
        self.wall.setToolTip(tr("The thickness of the wall of the protector"))
        self.feet = QSpinBox()
        self.feet.setRange(int(HW_RANGES["feet"][1]), int(HW_RANGES["feet"][2]))
        self.feet.setValue(int(o["feet"]))
        self.feet.setToolTip(tr("How many feet to print, up to eight"))
        self.foot_d = self._mm("foot_d", o["foot_d"])
        self.foot_d.setToolTip(tr("The diameter of a foot"))
        self.foot_h = self._mm("foot_h", o["foot_h"])
        self.foot_h.setToolTip(tr("The height of a foot"))
        self.cups = QSpinBox()
        self.cups.setRange(int(HW_RANGES["cups"][1]), int(HW_RANGES["cups"][2]))
        self.cups.setValue(int(o["cups"]))
        self.cups.setToolTip(tr("How many handle cups to print, up to four"))
        self.cup_w = self._mm("cup_w", o["cup_w"])
        self.cup_w.setToolTip(tr("The width of the opening of a handle cup"))
        self.cup_h = self._mm("cup_h", o["cup_h"])
        self.cup_h.setToolTip(tr("The height of the opening of a handle cup"))
        self.cup_d = self._mm("cup_d", o["cup_d"])
        self.cup_d.setToolTip(tr("How deep the cup of a handle cup reaches into the panel"))
        self.cup_note = note("")
        self.grille = QCheckBox()
        self.grille.setChecked(bool(o["grille"]))
        self.grille.setToolTip(tr("Print a frame for acoustic cloth in front of the drivers"))
        self.grille_bar = self._mm("grille_bar", o["grille_bar"])
        self.grille_bar.setToolTip(tr("The width of the bars of the grille frame"))
        self.grille_t = self._mm("grille_t", o["grille_t"])
        self.grille_t.setToolTip(tr("The thickness of the bars of the grille frame"))
        self.grille_note = note("")
        for box in (self.grille_bar, self.grille_t):
            box.valueChanged.connect(self._grille_note)
        for box in (self.cup_w, self.cup_h, self.wall):
            box.valueChanged.connect(self._cup_note)
        form.addRow(tr("Corner protectors"), self.corners)
        form.addRow(tr("Leg length"), self.edge)
        form.addRow(tr("Wall"), self.wall)
        form.addRow(tr("Feet"), self.feet)
        form.addRow(tr("Diameter"), self.foot_d)
        form.addRow(tr("Height"), self.foot_h)
        form.addRow(tr("Handle cups"), self.cups)
        form.addRow(tr("Width"), self.cup_w)
        form.addRow(tr("Height"), self.cup_h)
        form.addRow(tr("Depth"), self.cup_d)
        form.addRow(self.cup_note)
        form.addRow(tr("Grille frame"), self.grille)
        form.addRow(tr("Bar width"), self.grille_bar)
        form.addRow(tr("Thickness"), self.grille_t)
        form.addRow(self.grille_note)
        self._cup_note()
        self._grille_note()
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(buttons)

    def _mm(self, key, value):
        """A millimetre box with the range of its field."""
        _default, lo, hi = HW_RANGES[key]
        box = QDoubleSpinBox()
        box.setRange(lo, hi)
        box.setSingleStep(0.5)
        box.setSuffix(" mm")
        box.setValue(value)
        return box

    def _cup_note(self, *_args):
        """The hole to saw for the handle cups, under the fields: it follows the width, the
        height and the wall of the cup, as `handle_cutout` says."""
        w, h = cabinet_hardware.handle_cutout(self.cup_w.value(), self.cup_h.value(),
                                              self.wall.value())
        self.cup_note.setText(tr("Saw a hole of {w} x {h} mm for each handle").format(
            w=f"{w:g}", h=f"{h:g}"))

    def _grille_note(self, *_args):
        """The size of the frame for this cabinet and where the magnets go, under the fields: it
        follows the cabinet of the dialog, the bar width and the bed."""
        if self.cabinet_design is None:
            self.grille_note.setText("")
            return
        w, h, where = cabinet_hardware.grille_size(self.cabinet_design)
        n = len(cabinet_hardware.grille_split(w, h, self.grille_bar.value(), self._bed))
        text = trn("Frame {w} x {h} mm in {n} piece.",
                   "Frame {w} x {h} mm in {n} pieces.", n).format(w=round(w), h=round(h), n=n)
        self.grille_note.setText(f"{text} {where}")

    def grille_size(self) -> dict:
        """The size of the frame for this cabinet, as ``make_cabinet_hardware`` wants it; empty
        when there is no cabinet to size it to."""
        if self.cabinet_design is None:
            return {}
        w, h, _where = cabinet_hardware.grille_size(self.cabinet_design)
        return {"grille_w": w, "grille_h": h}

    def values(self) -> dict:
        """What stands in the fields, as ``make_cabinet_hardware`` wants it."""
        return {"corners": int(self.corners.value()), "edge": self.edge.value(),
                "wall": self.wall.value(), "feet": int(self.feet.value()),
                "foot_d": self.foot_d.value(), "foot_h": self.foot_h.value(),
                "cups": int(self.cups.value()), "cup_w": self.cup_w.value(),
                "cup_h": self.cup_h.value(), "cup_d": self.cup_d.value(),
                "grille": int(self.grille.isChecked()), "grille_bar": self.grille_bar.value(),
                "grille_t": self.grille_t.value()}


class SpeakerCabinetDialog(QDialog):
    """The "Speaker Cabinet…" dialog: the driver, the box, the port, and what that makes.

    The left side asks, the right side answers with the curves, the warnings and the cut
    list. The curves are those of the cabinet that is really built: when the port does not
    fit, ``speaker_box.built_design`` says what the box is without it and the curves follow.
    """

    SHEET = SHEET
    MODEL = MODEL

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.mode = self.SHEET
        self._closed = False
        self._sync = False
        self._touched_port = False
        self._design = None
        self._curves = None
        self._box_pair = None           # the fc and the Qtc of the sealed box of the fields
        self._shop = []                 # what to buy for the crossover, from its netlist
        self._kit_prices = dict(speaker_kit.DEFAULT_PRICES)   # the prices of the Costs page
        self._cuts = []
        self._parts = []
        self._compare = []              # the numbers of the cabinet of the fields
        self._ref_compare = []          # their numbers, in the same order as the list
        self._error = ""
        self._refs = []                 # the designs the user keeps beside this cabinet
        self._ref_curves = []           # their curves, as the background job gave them
        self._refs_job = None           # the job that computes them, if it still runs
        self._refs_seq = 0              # how many lists were asked for; the answer is one of them
        self._renaming = False          # the list is being built, not edited by the hand
        self._pieces_key = None           # the waveguide the note on the screen is about
        self._pieces_job = None           # the search that is still running, if any
        self._pieces_text = ""            # what the note says about the pieces
        self._pieces_timer = QTimer(self)
        self._pieces_timer.setSingleShot(True)
        self._pieces_timer.setInterval(PIECES_DELAY_MS)
        self._pieces_timer.timeout.connect(self._ask_pieces)
        self._custom_parts = {}           # the values the search found, when the hand asked
        self._tuned_at = None             # the fields those values were searched for
        self._tune_job = None             # the search of the crossover that still runs, if any
        # what was measured: per curve the name of its file and the curve itself, or nothing
        self._measured = {field: None for field, _kind in MEASURED}
        # the measured impedance of the built box, drawn beside the model on its graph
        self._box_zma = None
        # the measured response of the built box, drawn beside the model on the response graph
        self._box_frd = None
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(REFRESH_DELAY_MS)
        self._timer.timeout.connect(self._recompute)
        self.setWindowTitle(tr("Speaker Cabinet"))
        self.resize(980, 720)
        top = QHBoxLayout()
        top.addWidget(self._asks(), 1)
        top.addLayout(self._answers(), 2)
        lay = QVBoxLayout(self)
        lay.addLayout(top, 1)
        lay.addLayout(self._buttons())
        self._restore()
        self._show_room()
        self._enable_fields()
        self._refs = self._load_references()
        self._show_references()
        self._refresh_references()
        self._recompute()

    # ------------------------------------------------------------------ the questions
    def _asks(self) -> QWidget:
        """The pages of questions: the driver, the box, the port, the horn and the top."""
        self.tabs = QTabWidget()
        self.tabs.addTab(self._driver_page(), tr("Driver"))
        self.tabs.addTab(self._cabinet_page(), tr("Cabinet"))
        self._port_tab = self.tabs.addTab(self._port_page(), tr("Port"))
        self._passive_tab = self.tabs.addTab(self._passive_page(), tr("Radiator"))
        self.dsp_page = DspPage(self)
        self._dsp_tab = self.tabs.addTab(self.dsp_page, tr("DSP"))
        self._horn_tab = self.tabs.addTab(self._horn_page(), tr("Horn"))
        self._top_tab = self.tabs.addTab(self._top_page(), tr("Top cabinet"))
        self._hl_top_tab = self.tabs.addTab(self._hl_top_page(), tr("Horn"))
        self._bandpass_tab = self.tabs.addTab(self._bandpass_page(), tr("Bandpass"))
        self._room_tab = self.tabs.addTab(self._room_page(), tr("Room and cable"))
        self.tabs.setMaximumWidth(430)
        return self.tabs

    def _driver_page(self) -> QWidget:
        page = QWidget()
        lay = QFormLayout(page)
        self.driver = BrandCombo()
        self.driver.setToolTip(tr("The driver that goes in the box; the data come from the "
                                  "datasheet Volura knows or from one you added yourself"))
        self.driver.currentIndexChanged.connect(self._driver_changed)
        self.b_add = QPushButton(tr("Add"))
        self.b_add.setToolTip(tr("Type the Thiele-Small data of a driver of your own"))
        self.b_edit = QPushButton(tr("Edit"))
        self.b_edit.setToolTip(tr("Change the driver you added yourself"))
        self.b_remove = QPushButton(tr("Remove"))
        self.b_remove.setToolTip(tr("Take the driver you added yourself away again"))
        self.b_add.clicked.connect(self._add_driver)
        self.b_edit.clicked.connect(self._edit_driver)
        self.b_remove.clicked.connect(self._remove_driver)
        row = QHBoxLayout()
        for button in (self.b_add, self.b_edit, self.b_remove):
            row.addWidget(button)
        self.count = self._spin("count", decimals=0, suffix="")
        self.count.setToolTip(tr("How many of this driver one cabinet holds"))
        self.wiring = self._combo("wiring")
        self.wiring.setToolTip(tr("Parallel gives a lower impedance; in series keeps the "
                                  "impedance of a single driver"))
        self.isobaric = self._combo("isobaric")
        self.isobaric.setToolTip(tr("Two drivers as one pair: the cone of the second against "
                                    "that of the first, or behind it"))
        self.kind = self._combo("kind")
        self.kind.setToolTip(tr("What the box is for; it decides the power and the band the "
                                "curves are worked out over"))
        self.driver_note = note("")
        self.ebp_note = note("")
        lay.addRow(tr("Driver"), self.driver)
        lay.addRow(row)
        lay.addRow(self.driver_note)
        lay.addRow(self.ebp_note)
        lay.addRow(tr("Drivers"), self.count)
        lay.addRow(tr("Wiring"), self.wiring)
        lay.addRow(tr("Isobaric"), self.isobaric)
        lay.addRow(tr("Cabinet for"), self.kind)
        return page

    def _cabinet_page(self) -> QWidget:
        page = QWidget()
        lay = QFormLayout(page)
        self.box = self._combo("box")
        self.box.setToolTip(tr("A sealed box is a closed air spring; in a vented one the port "
                               "lets the box help below its own resonance"))
        # a picture of every type beside its name, and a bigger one of the chosen type under
        # the list: where the driver sits and where the air comes out
        self.box.setIconSize(QSize(40, 32))
        for i in range(self.box.count()):
            self.box.setItemIcon(i, speaker_sketch.icon(str(self.box.itemData(i))))
        self.box_sketch = speaker_sketch.CabinetSketch()
        self.box_sketch.setToolTip(tr("A cut through the side of this kind of cabinet, the "
                                      "front at the left: the driver, the way the air goes "
                                      "and where it comes out"))
        self.box_sketch.set_kind(str(self.box.currentData()))
        self.box.currentIndexChanged.connect(
            lambda _i: self.box_sketch.set_kind(str(self.box.currentData())))
        self.box.currentIndexChanged.connect(self._box_changed)
        self.alignment = self._combo("alignment")
        self.alignment.setToolTip(tr("Volura searches the volume and the tuning that give a "
                                     "flat low end or the smallest box; you can also fill the "
                                     "two in yourself"))
        self.qtc = self._spin("qtc", decimals=3, suffix="")
        self.qtc.setToolTip(tr("How damped a sealed box is; 0.707 is the flattest low end "
                               "that still goes deep"))
        self.qtc_preset = QComboBox()
        self.qtc_preset.setToolTip(tr("A Qtc that is known to work well, in the field; the "
                                      "number you type yourself stays standing there too"))
        self.qtc_preset.addItem(tr("choose"), -1)
        for value, what in QTC_PRESETS:
            self.qtc_preset.addItem(f"{value:g} ({what})", value)
        self.qtc_preset.activated.connect(self._pick_qtc)
        self.vb = self._spin("vb", decimals=1, suffix=" l")
        self.vb.setToolTip(tr("The net volume inside the box, without the driver and the port"))
        self.fb = self._spin("fb", decimals=1, suffix=" Hz")
        self.fb.setToolTip(tr("The frequency the port is tuned to"))
        self.thickness = self._spin("thickness")
        self.thickness.setToolTip(tr("The board the panels are sawn from"))
        self.material = self._combo("material")
        self.material.setToolTip(tr("Birch multiplex is the stiffer board and rings at a higher "
                                    "pitch, so a panel of it needs bracing later than one of MDF "
                                    "of the same thickness"))
        self.joints = self._combo("joints")
        self.joints.setToolTip(tr("Butt joints are the normal ones for a thick board and a CNC "
                                  "router; finger joints need a thin sheet and a laser"))
        self.recess = self._spin("recess", decimals=0, suffix=" mm")
        self.recess.setSpecialValueText(tr("flush"))
        self.recess.setToolTip(tr("Sets the front back behind the edges of the cabinet, so a "
                                  "grille fits flush in the frame in front of it; the air "
                                  "inside stays the same. Needs butt joints"))
        self.shape = self._combo("shape")
        self.shape.setToolTip(tr("The golden ratio keeps the room modes quiet; fixed sizes fit "
                                 "a panel that is already there"))
        self.lock_width = self._spin("lock_width", decimals=0)
        self.lock_width.setToolTip(tr("The outside width the cabinet must fit"))
        self.lock_height = self._spin("lock_height", decimals=0)
        self.lock_height.setToolTip(tr("The outside height the cabinet must fit"))
        self.extra = self._spin("extra", decimals=0, suffix=" %")
        self.extra.setToolTip(tr("How much of the air the bracing and the terminal may take; "
                                 "the box becomes a little bigger for it"))
        self.terminal = self._spin("terminal")
        self.terminal.setToolTip(tr("The size of the connector plate in the back wall; 0 "
                                    "leaves it out"))
        self.power = self._spin("power", decimals=0, suffix=" W")
        self.power.setToolTip(tr("The power the curves are computed with; 0 takes what the "
                                 "datasheet says the driver handles"))
        self.free_space = QCheckBox(tr("free space, not standing on the floor"))
        self.free_space.setToolTip(tr("A cabinet on the floor radiates into a half space, "
                                      "which is 3 dB louder down low than one in free air"))
        self.cabinet_space = self._combo("cabinet_space")
        self.cabinet_space.setToolTip(tr("On the floor the cabinet radiates into a half space; "
                                         "in free air it has that help without the floor; free "
                                         "standing lets the edges of its own front do the work, "
                                         "with the step where the shape of the front puts it"))
        self.filters = QCheckBox(tr("compute with the filters of the crossover"))
        self.filters.setToolTip(tr("A subwoofer is high-passed below its tuning, which keeps "
                                   "the cone from moving where the port cannot help"))
        self.hipass = self._spin("hipass", decimals=1, suffix=" Hz")
        self.hipass.setSpecialValueText(tr("none"))
        self.hipass.setToolTip(tr("The high-pass of the crossover; below it the cone is "
                                  "protected but does nothing"))
        self.lowpass = self._spin("lowpass", decimals=1, suffix=" Hz")
        self.lowpass.setSpecialValueText(tr("none"))
        self.lowpass.setToolTip(tr("The low-pass above which the sub is not used; it also "
                                    "decides how short the port has to be"))
        lay.addRow(tr("Cabinet type"), self.box)
        lay.addRow(self.box_sketch)
        lay.addRow(tr("Alignment"), self.alignment)
        qtc_line = QHBoxLayout()
        qtc_line.setContentsMargins(0, 0, 0, 0)
        qtc_line.addWidget(self.qtc, 1)
        qtc_line.addWidget(self.qtc_preset)
        lay.addRow(tr("Target Qtc"), qtc_line)
        lay.addRow(tr("Net volume"), self.vb)
        lay.addRow(tr("Tuning"), self.fb)
        self.b_box_frd = QPushButton(tr("Measured response of the box…"))
        self.b_box_frd.setToolTip(tr("The level of this box as it was built and measured, in an "
                                     "FRD file; the curve is drawn beside the model on the "
                                     "response graph, shifted to it between 200 and 500 Hz, and "
                                     "the note under that graph says where its low end really is"))
        self.b_box_frd.clicked.connect(self._load_box_frd)
        self.b_box_zma = QPushButton(tr("Measured impedance of the box…"))
        self.b_box_zma.setToolTip(tr("The impedance of this box as it was built and measured, "
                                     "in a ZMA file; the dip between the two peaks is the tuning "
                                     "the port really has, and the note under the impedance "
                                     "graph says what to change about the port"))
        self.b_box_zma.clicked.connect(self._load_box_zma)
        self.b_box_zma_clear = QPushButton(tr("Clear"))
        self.b_box_zma_clear.setToolTip(tr("Remove the measured curves"))
        self.b_box_zma_clear.clicked.connect(self._clear_box_zma)
        zma_row = QHBoxLayout()
        zma_row.addWidget(self.b_box_frd)
        zma_row.addWidget(self.b_box_zma)
        zma_row.addWidget(self.b_box_zma_clear)
        zma_row.addStretch(1)
        lay.addRow(tr("Measured impedance"), zma_row)
        lay.addRow(tr("Panel thickness"), self.thickness)
        lay.addRow(tr("Panel material"), self.material)
        lay.addRow(tr("Joints"), self.joints)
        lay.addRow(tr("Front recess"), self.recess)
        lay.addRow(tr("Shape"), self.shape)
        lay.addRow(tr("Width"), self.lock_width)
        lay.addRow(tr("Height"), self.lock_height)
        lay.addRow(tr("Bracing"), self.extra)
        lay.addRow(tr("Terminal plate"), self.terminal)
        lay.addRow(tr("Power"), self.power)
        lay.addRow(self.free_space)
        self.cabinet_space_label = QLabel(tr("Room"))
        lay.addRow(self.cabinet_space_label, self.cabinet_space)
        lay.addRow(self.filters)
        lay.addRow(tr("High-pass"), self.hipass)
        lay.addRow(tr("Low-pass"), self.lowpass)
        return page

    def _port_page(self) -> QWidget:
        page = QWidget()
        lay = QFormLayout(page)
        self.port_kind = self._combo("port_kind")
        self.port_kind.setToolTip(tr("Round tubes are bought or printed; a slot is built from "
                                     "two boards; corners use all four corners of the front"))
        self.port_kind.currentIndexChanged.connect(self._port_kind_changed)
        self.port_count = self._spin("port_count", decimals=0, suffix="")
        self.port_count.setToolTip(tr("Two tubes of the same diameter move the same air half "
                                      "as fast as one"))
        self.port_area = self._spin("port_area", decimals=0, suffix=" mm2")
        self.port_area.setSpecialValueText(tr("automatic"))
        self.port_area.setToolTip(tr("The open area of one mouth of the port; what the tuning "
                                      "needs is filled in by Volura"))
        self.port_side = self._combo("port_side")
        self.port_side.setToolTip(tr("A slot runs along one edge of the front and up the "
                                     "inside of the back wall"))
        self.printed_port = QCheckBox(tr("print the port tube with flared ends"))
        self.printed_port.setToolTip(tr("A printed tube is built separately and its bore "
                                        "widens at both ends, so it chuffs later and may "
                                        "be a little narrower; only a round tube can be "
                                        "printed"))
        self.b_port_flow = QPushButton(tr("Watch the air in the port"))
        self.b_port_flow.clicked.connect(self._watch_port)
        self.port_note = note("")
        lay.addRow(tr("Port"), self.port_kind)
        lay.addRow(self.port_note)
        lay.addRow(tr("Number of ports"), self.port_count)
        lay.addRow(tr("Port area"), self.port_area)
        lay.addRow(tr("Mouth at"), self.port_side)
        lay.addRow(self.printed_port)
        lay.addRow(self.b_port_flow)
        return page

    def _passive_page(self) -> QWidget:
        page = QWidget()
        lay = QFormLayout(page)
        self.pr_radiator = BrandCombo()
        self.pr_radiator.setToolTip(tr("The radiator that goes in the box; Volura cuts the hole "
                                       "its datasheet gives and knows how deep it is"))
        self.pr_radiator.currentIndexChanged.connect(self._radiator_changed)
        self.b_pr_add = QPushButton(tr("Add"))
        self.b_pr_add.setToolTip(tr("Type the data of a passive radiator of your own"))
        self.b_pr_edit = QPushButton(tr("Edit"))
        self.b_pr_edit.setToolTip(tr("Change the radiator you added yourself"))
        self.b_pr_remove = QPushButton(tr("Remove"))
        self.b_pr_remove.setToolTip(tr("Take the radiator you added yourself away again"))
        self.b_pr_add.clicked.connect(self._add_radiator)
        self.b_pr_edit.clicked.connect(self._edit_radiator)
        self.b_pr_remove.clicked.connect(self._remove_radiator)
        pr_row = QHBoxLayout()
        for button in (self.b_pr_add, self.b_pr_edit, self.b_pr_remove):
            pr_row.addWidget(button)
        self.pr_side = self._combo("pr_side")
        self.pr_side.setToolTip(tr("The panel the radiators are built in; the box grows so that "
                                   "the frame fits, a panel too small for all of them shares "
                                   "them out over two, and in the back the terminal plate moves "
                                   "down"))
        self.pr_data = note("")
        self.pr_data.setWordWrap(True)
        self.pr_sd_cm2 = self._spin("pr_sd_cm2", decimals=1, suffix=" cm2")
        self.pr_sd_cm2.setSpecialValueText(tr("same as the cone"))
        self.pr_sd_cm2.setToolTip(tr("The area of the diaphragm of one radiator; 0 takes the "
                                     "area of the cone, as a radiator that came with the "
                                     "driver has"))
        self.pr_mms = self._spin("pr_mms", decimals=1, suffix=" g")
        self.pr_mms.setToolTip(tr("The moving mass of one radiator, without the mass that is "
                                  "added to it"))
        self.pr_vas = self._spin("pr_vas", decimals=1, suffix=" l")
        self.pr_vas.setToolTip(tr("The volume of air whose spring is that of the suspension of "
                                  "the radiator; without this number there is nothing to tune"))
        self.pr_qms = self._spin("pr_qms", decimals=2, suffix="")
        self.pr_qms.setToolTip(tr("How damped the surround of the radiator is; a plain unit is "
                                  "round 5 and a rubber surround is lower"))
        self.pr_xmax = self._spin("pr_xmax", decimals=1, suffix=" mm")
        self.pr_xmax.setSpecialValueText(tr("unknown"))
        self.pr_xmax.setToolTip(tr("How far the diaphragm may travel in one direction; with it "
                                    "Volura can say how loud the box gets before the radiator "
                                    "bottoms"))
        self.pr_count = self._spin("pr_count", decimals=0, suffix="")
        self.pr_count.setToolTip(tr("Two radiators of the same area move the same air at half "
                                    "the speed of one, so each of them travels half as far"))
        self.pr_added = self._spin("pr_added", decimals=1, suffix=" g")
        self.pr_added.setSpecialValueText(tr("none"))
        self.pr_added.setToolTip(tr("The extra mass on every radiator: washers, or the plate "
                                     "the maker glues in; this is what tunes the box"))
        self.pr_note = note("")
        self.pr_note.setWordWrap(True)
        lay.addRow(tr("Radiator"), self.pr_radiator)
        lay.addRow(pr_row)
        lay.addRow(self.pr_data)
        lay.addRow(tr("Panel"), self.pr_side)
        lay.addRow(tr("Radiator area"), self.pr_sd_cm2)
        lay.addRow(tr("Moving mass"), self.pr_mms)
        lay.addRow(tr("Vas"), self.pr_vas)
        lay.addRow(tr("Qms"), self.pr_qms)
        lay.addRow(tr("Xmax"), self.pr_xmax)
        lay.addRow(tr("Number of radiators"), self.pr_count)
        lay.addRow(tr("Added mass"), self.pr_added)
        lay.addRow(self.pr_note)
        return page

    def _horn_page(self) -> QWidget:
        page = QWidget()
        lay = QFormLayout(page)
        self.fc = self._spin("fc", decimals=1, suffix=" Hz")
        self.fc.setToolTip(tr("The frequency the horn is built to come down to"))
        self.size = self._spin("size", decimals=0, suffix=" %")
        self.size.setToolTip(tr("How big the mouth is of the one the rules would pick for this "
                                "cutoff; a smaller mouth makes a shorter, quieter horn"))
        self.flare = self._combo("flare")
        self.flare.setToolTip(tr("How the air of the duct grows from the throat to the mouth"))
        self.space = self._combo("space")
        self.space.setToolTip(tr("The room the horn stands in: the floor, a wall or a corner "
                                 "make the low end louder"))
        self.compression = self._spin("compression", decimals=2, suffix=" x")
        self.compression.setToolTip(tr("How much harder the throat drives the duct than the "
                                       "mouth; only a front loaded horn uses it"))
        self.tap = self._spin("tap", decimals=2, suffix="")
        self.tap.setSpecialValueText(tr("rules"))
        self.tap.setToolTip(tr("How far along the path the driver opens into a tapped horn; "
                                "Volura searches the best place when you leave it"))
        self.st_cm2 = self._spin("st_cm2", decimals=0, suffix=" cm2")
        self.st_cm2.setSpecialValueText(tr("automatic"))
        self.st_cm2.setToolTip(tr("The area of the throat; the size of the driver decides it "
                                   "when you leave it"))
        self.sm_cm2 = self._spin("sm_cm2", decimals=0, suffix=" cm2")
        self.sm_cm2.setSpecialValueText(tr("automatic"))
        self.sm_cm2.setToolTip(tr("The area of the mouth; the cutoff decides it when you "
                                   "leave it"))
        self.length = self._spin("length", decimals=0, suffix=" mm")
        self.length.setSpecialValueText(tr("automatic"))
        self.length.setToolTip(tr("The length of the duct along its middle; the cutoff decides "
                                   "it when you leave it"))
        self.vrc = self._spin("vrc", decimals=1, suffix=" l")
        self.vrc.setSpecialValueText(tr("automatic"))
        self.vrc.setToolTip(tr("The room behind the cone of a front loaded horn; it loads the "
                                 "cone where the duct alone would leave it free"))
        self.vtc = self._spin("vtc", decimals=1, suffix=" l")
        self.vtc.setSpecialValueText(tr("automatic"))
        self.vtc.setToolTip(tr("The room round the throat; it softens the step the air makes "
                                "as it leaves the cone"))
        self.horn_width = self._spin("horn_width", decimals=0)
        self.horn_width.setSpecialValueText(tr("free"))
        self.horn_width.setToolTip(tr("The outside width the horn must fit; Volura chooses it "
                                       "when you leave it free"))
        self.horn_depth = self._spin("horn_depth", decimals=0)
        self.horn_depth.setSpecialValueText(tr("free"))
        self.horn_depth.setToolTip(tr("The outside depth the horn must fit at the most; Volura "
                                       "chooses it when you leave it free"))
        self.horn_height = self._spin("horn_height", decimals=0)
        self.horn_height.setSpecialValueText(tr("free"))
        self.horn_height.setToolTip(tr("The outside height the horn must fit at the most; "
                                        "Volura chooses it when you leave it free"))
        lay.addRow(tr("Low cutoff"), self.fc)
        lay.addRow(tr("Mouth size"), self.size)
        lay.addRow(tr("Flare"), self.flare)
        lay.addRow(tr("Room"), self.space)
        lay.addRow(tr("Throat compression"), self.compression)
        lay.addRow(tr("Tap point"), self.tap)
        lay.addRow(tr("Throat area"), self.st_cm2)
        lay.addRow(tr("Mouth area"), self.sm_cm2)
        lay.addRow(tr("Horn length"), self.length)
        lay.addRow(tr("Throat chamber"), self.vtc)
        lay.addRow(tr("Rear chamber"), self.vrc)
        lay.addRow(tr("Width"), self.horn_width)
        lay.addRow(tr("Depth"), self.horn_depth)
        lay.addRow(tr("Height"), self.horn_height)
        self.b_horn_flow = QPushButton(tr("Watch the air in the horn"))
        self.b_horn_flow.clicked.connect(self._watch_horn)
        self.b_horn_flow.setToolTip(tr("See the air of this horn move through its folds on the "
                                       "grid the solver works on, at the corner the horn plays "
                                       "down to and at the speed the throat runs at the power of "
                                       "this cabinet"))
        lay.addRow(self.b_horn_flow)
        return page

    def _top_page(self) -> QWidget:
        """The two-way top: the horn driver, its waveguide, the crossover and the print bed."""
        page = QWidget()
        lay = QFormLayout(page)
        self.cd = QComboBox()
        self.cd.setToolTip(tr("The compression driver on the waveguide; the data come from the "
                              "values Volura knows or from ones you added yourself"))
        self.cd.currentIndexChanged.connect(self._cd_changed)
        self.b_cd_add = QPushButton(tr("Add"))
        self.b_cd_add.setToolTip(tr("Type the data of a horn driver of your own"))
        self.b_cd_edit = QPushButton(tr("Edit"))
        self.b_cd_edit.setToolTip(tr("Change the horn driver you added yourself"))
        self.b_cd_remove = QPushButton(tr("Remove"))
        self.b_cd_remove.setToolTip(tr("Take the horn driver you added yourself away again"))
        self.b_cd_add.clicked.connect(self._add_cd)
        self.b_cd_edit.clicked.connect(self._edit_cd)
        self.b_cd_remove.clicked.connect(self._remove_cd)
        row = QHBoxLayout()
        for button in (self.b_cd_add, self.b_cd_edit, self.b_cd_remove):
            row.addWidget(button)
        self.cd_note = note("")
        self.cd_note.setWordWrap(True)
        self.b_w_frd = QPushButton(tr("Load FRD…"))
        self.b_w_frd.setToolTip(tr("The response of the woofer as it was measured, in an FRD "
                                   "file; from then on the curves of the top play that "
                                   "measurement instead of what Volura models"))
        self.b_w_zma = QPushButton(tr("Load ZMA…"))
        self.b_w_zma.setToolTip(tr("The impedance of the woofer as it was measured, in a ZMA "
                                   "file; the crossover is built on that curve instead of on the "
                                   "box it stands in"))
        self.b_w_clear = QPushButton(tr("Clear"))
        self.b_w_clear.setToolTip(tr("Back to the values of the driver and of the box"))
        self.w_meas_note = note("")
        self.w_meas_note.setWordWrap(True)
        self.b_c_frd = QPushButton(tr("Load FRD…"))
        self.b_c_frd.setToolTip(tr("The response of the horn driver as it was measured, on its "
                                   "waveguide; the measurement is the finished thing, so the "
                                   "waveguide and the offset no longer add anything to it"))
        self.b_c_zma = QPushButton(tr("Load ZMA…"))
        self.b_c_zma.setToolTip(tr("The impedance of the horn driver as it was measured; the "
                                   "L-pad of the branch is worked out on that curve"))
        self.b_c_clear = QPushButton(tr("Clear"))
        self.b_c_clear.setToolTip(tr("Back to the values of the horn driver"))
        self.c_meas_note = note("")
        self.c_meas_note.setWordWrap(True)
        self.b_w_frd.clicked.connect(lambda checked=False: self._load_measured("woofer_frd"))
        self.b_w_zma.clicked.connect(lambda checked=False: self._load_measured("woofer_zma"))
        self.b_w_clear.clicked.connect(lambda checked=False: self._clear_measured("woofer"))
        self.b_c_frd.clicked.connect(lambda checked=False: self._load_measured("cd_frd"))
        self.b_c_zma.clicked.connect(lambda checked=False: self._load_measured("cd_zma"))
        self.b_c_clear.clicked.connect(lambda checked=False: self._clear_measured("cd"))
        self.top_box = self._combo("top_box")
        self.top_box.setToolTip(tr("The box the woofer of the top lives in; the waveguide goes "
                                   "on the front of that box"))
        self.th_h = self._spin("th_h", decimals=0, suffix=" °")
        self.th_h.setToolTip(tr("How wide the waveguide spreads the high notes; 90 degrees is "
                                "the usual one for a top in a room"))
        self.th_v = self._spin("th_v", decimals=0, suffix=" °")
        self.th_v.setToolTip(tr("How high the waveguide spreads them; a horn driver on a "
                                "waveguide is nearly always narrower vertically than "
                                "horizontally"))
        self.f_ctrl = self._spin("f_ctrl", decimals=0, suffix=" Hz")
        self.f_ctrl.setSpecialValueText(tr("crossover"))
        self.f_ctrl.setToolTip(tr("How low the waveguide keeps these angles; below it the "
                                  "mouth is too small to hold them"))
        self.wg_length = self._spin("wg_length", decimals=0, suffix=" mm")
        self.wg_length.setSpecialValueText(tr("rule"))
        self.wg_length.setToolTip(tr("How deep the waveguide is milled; the rule of Keele "
                                      "decides it when you leave it"))
        self.wg_roll = self._spin("wg_roll", decimals=1, suffix=" mm")
        self.wg_roll.setSpecialValueText(tr("none"))
        self.wg_roll.setToolTip(tr("How far the mouth of the printed waveguide is rolled back at "
                                   "its end; the hole in the front and the rim grow with it, and "
                                   "the waveguide still prints as one piece"))
        self.wg_note = note("")
        self.wg_note.setWordWrap(True)
        self.order = self._combo("order")
        self.order.setToolTip(tr("24 dB is the usual Linkwitz-Riley crossover; 12 dB is one "
                                 "coil less but plays the horn driver the other way round"))
        self.fx = self._spin("fx", decimals=0, suffix=" Hz")
        self.fx.setSpecialValueText(tr("automatic"))
        self.fx.setToolTip(tr("The frequency where the woofer hands over; the lowest the horn "
                               "driver allows is filled in by Volura"))
        self.pad = self._spin("pad", decimals=1, suffix=" dB")
        self.pad.setSpecialValueText(tr("automatic"))
        self.pad.setToolTip(tr("How much of the level of the horn driver an L-pad takes away; "
                                "what brings it to the level of the woofer is filled in"))
        self.zobel = QCheckBox(tr("compensate the coil of the woofer with a Zobel network"))
        self.zobel.setToolTip(tr("A coil in the voice coil lifts the level at the top of the "
                                 "band; a resistor and a capacitor across the driver keep it "
                                 "flat"))
        self.zobel.toggled.connect(self._changed)
        self.bsc = QCheckBox(tr("compensate the baffle step of a top that stands free"))
        self.bsc.setToolTip(tr("Standing free, the woofer loses 6 dB below the baffle step; a "
                               "coil with a resistor across it takes as much off above it, "
                               "so the level stays even. On the floor or against a wall it "
                               "is not needed"))
        self.bsc.toggled.connect(self._changed)
        self.lossy = QCheckBox(tr("compute the crossover with coils and capacitors of the shop"))
        self.lossy.setToolTip(tr("A coil has a winding resistance and a capacitor an internal "
                                 "loss; both take a little of the level off, and both have to be "
                                 "bought for what runs through them"))
        self.lossy.toggled.connect(self._changed)
        self.b_tune = QPushButton(tr("Optimize the crossover"))
        self.b_tune.setToolTip(tr("Look for the values of the coils, capacitors and pad "
                                  "resistors that make the sum of the two branches as flat as "
                                  "these drivers allow; what stands in the ladder stays in the "
                                  "ladder"))
        self.b_tune.clicked.connect(self._ask_tune)
        self.b_untune = QPushButton(tr("Reset to textbook"))
        self.b_untune.setToolTip(tr("Back to the values of the books: the parts, the drawing and "
                                    "the shop list speak about the crossover of the tables again"))
        self.b_untune.setEnabled(False)
        self.b_untune.clicked.connect(self._reset_tune)
        self.tune_note = note("")
        self.tune_note.setWordWrap(True)
        self.wire = self._spin("wire", decimals=2, suffix=" mm")
        self.wire.setToolTip(tr("The diameter of the wire the coils are wound in; a thicker wire "
                                "loses less but does not always find room on the bobbin"))
        self.core = self._combo("core")
        self.core.setToolTip(tr("Ferrite or iron powder needs far less turns, so the wire is "
                                "shorter and the coil loses much less; it costs a little at the "
                                "top of the band"))
        self.cap_type = self._combo("cap_type")
        self.cap_type.setToolTip(tr("Film capacitors hardly lose anything and are what belongs "
                                    "in a crossover; electrolytic ones are cheaper and lose "
                                    "more"))
        self.crest = self._spin("crest", decimals=1, suffix=" dB")
        self.crest.setToolTip(tr("How much louder the peaks of the music are than its average; "
                                 "6 dB is the usual figure of pink noise, and it is the peak a "
                                 "capacitor has to hold"))
        self.edge = self._combo("edge")
        self.edge.setToolTip(tr("Rounded or chamfered front edges soften the ripple round the "
                                "baffle step; the router does them after gluing"))
        self.edge_r = self._spin("edge_r", decimals=0, suffix=" mm")
        self.edge_r.setToolTip(tr("The radius of the round-over or the leg of the chamfer, at "
                                  "most the thickness of the board"))
        self.cd_offset = self._spin("cd_offset", decimals=0, suffix=" mm")
        self.cd_offset.setSpecialValueText(tr("flush"))
        self.cd_offset.setToolTip(tr("How far the mouth of the horn driver stands behind that "
                                     "of the woofer; the two branches have to arrive together"))
        lay.addRow(tr("Horn driver"), self.cd)
        lay.addRow(row)
        lay.addRow(self.cd_note)
        w_row = QHBoxLayout()
        for button in (self.b_w_frd, self.b_w_zma, self.b_w_clear):
            w_row.addWidget(button)
        w_row.addStretch(1)
        c_row = QHBoxLayout()
        for button in (self.b_c_frd, self.b_c_zma, self.b_c_clear):
            c_row.addWidget(button)
        c_row.addStretch(1)
        lay.addRow(tr("Measured woofer"), w_row)
        lay.addRow(self.w_meas_note)
        lay.addRow(tr("Measured horn driver"), c_row)
        lay.addRow(self.c_meas_note)
        lay.addRow(tr("Woofer box"), self.top_box)
        lay.addRow(tr("Horizontal coverage"), self.th_h)
        lay.addRow(tr("Vertical coverage"), self.th_v)
        lay.addRow(tr("Pattern frequency"), self.f_ctrl)
        lay.addRow(tr("Waveguide length"), self.wg_length)
        lay.addRow(tr("Mouth roll-back"), self.wg_roll)
        lay.addRow(self.wg_note)
        lay.addRow(tr("Crossover"), self.order)
        lay.addRow(tr("Crossover frequency"), self.fx)
        lay.addRow(tr("Attenuation"), self.pad)
        lay.addRow(self.zobel)
        lay.addRow(self.bsc)
        lay.addRow(self.lossy)
        tune_row = QHBoxLayout()
        tune_row.addWidget(self.b_tune)
        tune_row.addWidget(self.b_untune)
        tune_row.addStretch(1)
        lay.addRow(tune_row)
        lay.addRow(self.tune_note)
        lay.addRow(tr("Wire diameter"), self.wire)
        lay.addRow(tr("Coil core"), self.core)
        lay.addRow(tr("Capacitors"), self.cap_type)
        lay.addRow(tr("Crest factor"), self.crest)
        lay.addRow(tr("Front edges"), self.edge)
        lay.addRow(tr("Edge size"), self.edge_r)
        lay.addRow(tr("Driver offset"), self.cd_offset)
        self.bed_w = self._spin("bed_w", decimals=0)
        self.bed_w.setToolTip(tr("The width of the bed the waveguide is printed on"))
        self.bed_d = self._spin("bed_d", decimals=0)
        self.bed_d.setToolTip(tr("The depth of that bed"))
        self.bed_h = self._spin("bed_h", decimals=0)
        self.bed_h.setToolTip(tr("The height of that bed"))
        self.wg_joint = self._combo("wg_joint")
        self.wg_joint.setToolTip(tr("A waveguide that does not fit the bed is cut in pieces; "
                                    "this is how they are joined"))
        self.wg_pieces_note = note("")
        self.wg_pieces_note.setWordWrap(True)
        lay.addRow(tr("Bed width"), self.bed_w)
        lay.addRow(tr("Bed depth"), self.bed_d)
        lay.addRow(tr("Bed height"), self.bed_h)
        lay.addRow(tr("Print joint"), self.wg_joint)
        lay.addRow(self.wg_pieces_note)
        return page

    def _hl_top_page(self) -> QWidget:
        """The horn-loaded top: the flare of its midbass; the horn driver, the waveguide and the
        crossover of this top stand on the Top page."""
        page = QWidget()
        lay = QFormLayout(page)
        self.hl_alignment = self._combo("hl_alignment")
        self.hl_alignment.setToolTip(tr("Volura searches the cutoff and the length of the flare "
                                        "that fit the band of the top; you can also fill the two "
                                        "in yourself"))
        self.hl_fc = self._spin("hl_fc", decimals=1, suffix=" Hz")
        self.hl_fc.setToolTip(tr("The frequency the horn is built to come down to"))
        self.hl_flare = self._combo("hl_flare")
        self.hl_flare.setToolTip(tr("How the air of the duct grows from the throat to the mouth"))
        self.hl_compression = self._spin("hl_compression", decimals=2, suffix=" x")
        self.hl_compression.setToolTip(tr("How much harder the throat drives the duct than the "
                                          "mouth; only a front loaded horn uses it"))
        self.hl_length = self._spin("hl_length", decimals=0, suffix=" mm")
        self.hl_length.setSpecialValueText(tr("automatic"))
        self.hl_length.setToolTip(tr("The length of the duct along its middle; the cutoff decides "
                                      "it when you leave it"))
        self.hl_vtc = self._spin("hl_vtc", decimals=1, suffix=" l")
        self.hl_vtc.setSpecialValueText(tr("automatic"))
        self.hl_vtc.setToolTip(tr("The room round the throat; it softens the step the air makes "
                                   "as it leaves the cone"))
        self.hl_vrc = self._spin("hl_vrc", decimals=1, suffix=" l")
        self.hl_vrc.setSpecialValueText(tr("automatic"))
        self.hl_vrc.setToolTip(tr("The room behind the cone of a front loaded horn; it loads the "
                                   "cone where the duct alone would leave it free"))
        lay.addRow(tr("Alignment"), self.hl_alignment)
        lay.addRow(tr("Low cutoff"), self.hl_fc)
        lay.addRow(tr("Flare"), self.hl_flare)
        lay.addRow(tr("Throat compression"), self.hl_compression)
        lay.addRow(tr("Horn length"), self.hl_length)
        lay.addRow(tr("Throat chamber"), self.hl_vtc)
        lay.addRow(tr("Rear chamber"), self.hl_vrc)
        return page

    def _bandpass_page(self) -> QWidget:
        """The bandpass subwoofer: the cone between its two chambers and the port of every one
        of them. A volume, a tuning or an area of 0 is what ``speaker_bandpass`` fills in from
        the driver, so every field here starts at automatic."""
        page = QWidget()
        lay = QFormLayout(page)
        self.bp_kind = self._combo("bp_kind")
        self.bp_kind.setToolTip(tr("A 4th order has a sealed rear chamber and radiates through "
                                   "its front port alone; a 6th order has a second, lower port "
                                   "behind the cone and stops a little deeper for it; with a horn "
                                   "mouth the front chamber opens into a short duct instead"))
        self.bp_alignment = self._combo("bp_alignment")
        self.bp_alignment.setToolTip(tr("Volura searches the two chambers, their tunings and "
                                        "their ports that give the flattest band; you can also "
                                        "fill them in yourself"))
        self.bp_vr = self._spin("bp_vr", decimals=1, suffix=" l")
        self.bp_vr.setSpecialValueText(tr("automatic"))
        self.bp_vr.setToolTip(tr("The chamber behind the cone: it sets the low end of the band, so "
                                 "the more air it has the lower the box goes"))
        self.bp_vf = self._spin("bp_vf", decimals=1, suffix=" l")
        self.bp_vf.setSpecialValueText(tr("automatic"))
        self.bp_vf.setToolTip(tr("The small stiff chamber in front of the cone that its port "
                                 "pushes against; it is the top of the band"))
        self.bp_fb = self._spin("bp_fb", decimals=1, suffix=" Hz")
        self.bp_fb.setSpecialValueText(tr("automatic"))
        self.bp_fb.setToolTip(tr("The note the front chamber and its port ring at; it decides how "
                                 "high the band goes"))
        self.bp_fr = self._spin("bp_fr", decimals=1, suffix=" Hz")
        self.bp_fr.setSpecialValueText(tr("automatic"))
        self.bp_fr.setToolTip(tr("The note of the rear port of a 6th order; it is tuned under the "
                                 "front one, which is what lets the box stop deeper"))
        self.bp_af = self._spin("bp_af", decimals=0, suffix=" cm²")
        self.bp_af.setSpecialValueText(tr("automatic"))
        self.bp_af.setToolTip(tr("The area of the mouth of the front port; 0 takes the area the "
                                 "speed of the air in it asks for"))
        self.bp_ar = self._spin("bp_ar", decimals=0, suffix=" cm²")
        self.bp_ar.setSpecialValueText(tr("automatic"))
        self.bp_ar.setToolTip(tr("The area of the mouth of the rear port of a 6th order"))
        self.bp_length = self._spin("bp_length", decimals=0, suffix=" mm")
        self.bp_length.setSpecialValueText(tr("automatic"))
        self.bp_length.setToolTip(tr("The length of the duct of the horn mouth, from its throat "
                                     "to the room"))
        self.bp_mouth = self._spin("bp_mouth", decimals=0, suffix=" cm²")
        self.bp_mouth.setSpecialValueText(tr("automatic"))
        self.bp_mouth.setToolTip(tr("The area the duct of the horn mouth opens into"))
        self.bp_note = note("")
        self.bp_note.setWordWrap(True)
        lay.addRow(tr("Alignment"), self.bp_alignment)
        lay.addRow(tr("Kind"), self.bp_kind)
        lay.addRow(tr("Rear volume"), self.bp_vr)
        lay.addRow(tr("Front volume"), self.bp_vf)
        lay.addRow(tr("Front tuning"), self.bp_fb)
        self.bp_fr_label = QLabel(tr("Rear tuning"))
        lay.addRow(self.bp_fr_label, self.bp_fr)
        lay.addRow(tr("Port area"), self.bp_af)
        self.bp_ar_label = QLabel(tr("Rear port area"))
        lay.addRow(self.bp_ar_label, self.bp_ar)
        self.bp_length_label = QLabel(tr("Horn length"))
        self.bp_mouth_label = QLabel(tr("Horn mouth"))
        lay.addRow(self.bp_length_label, self.bp_length)
        lay.addRow(self.bp_mouth_label, self.bp_mouth)
        lay.addRow(self.bp_note)
        return page

    def _room_page(self) -> QWidget:
        """The room the cabinet is calculated in and the cable that feeds it.

        Neither is a choice of the design: the air follows from where the cabinet stands and
        the cable from how it is wired, but both move the numbers, so they are asked here
        instead of being assumed.
        """
        page = QWidget()
        lay = QFormLayout(page)
        self.air_temp = self._spin("air_temp", decimals=1, suffix=" °C")
        self.air_temp.setToolTip(tr("The temperature the cabinet is calculated in; a warm "
                                    "room makes the sound travel faster and a port longer"))
        self.air_hum = self._spin("air_hum", decimals=0, suffix=" %")
        self.air_hum.setToolTip(tr("The relative humidity; it makes the air a little lighter "
                                   "and leaves the speed of sound alone"))
        self.air_press = self._spin("air_press", decimals=2, suffix=" hPa")
        self.air_press.setToolTip(tr("The pressure of the air; high up a mountain it is "
                                     "lighter and every chamber is a softer spring"))
        self.air_note = note("")
        self.added_mass = self._spin("added_mass", decimals=1, suffix=" g")
        self.added_mass.setSpecialValueText(tr("none"))
        self.added_mass.setToolTip(tr("Extra mass on every cone: a dust cap, a reinforcement "
                                       "or a coating; it lowers the resonance of the driver"))
        self.distance_m = self._spin("distance_m", decimals=2, suffix=" m")
        self.distance_m.setToolTip(tr("How far the listener sits from the cabinet; the curves "
                                      "are quoted there, the sensitivity stays at one metre"))
        self.cable_len = self._spin("cable_len", decimals=1, suffix=" m")
        self.cable_len.setSpecialValueText(tr("none"))
        self.cable_len.setToolTip(tr("The length of the cable between the amplifier and the "
                                      "cabinet, one way; the two wires together carry the "
                                      "current"))
        self.cable_mm2 = self._spin("cable_mm2", decimals=2, suffix=" mm²")
        self.cable_mm2.setToolTip(tr("The copper of that cable; what an amplifier can deliver "
                                     "through it is what is left of the damping"))
        self.cable_note = note("")
        self.hot_coil = QCheckBox(tr("Voice coil heating at full power"))
        self.hot_coil.setToolTip(tr("At the power of this design the wire of the coil stands "
                                    "some 180 K above the air of the room and is close to "
                                    "twice as resistive as it is cold; that costs level where "
                                    "the cone hangs on its own mass, and damping. Off, the "
                                    "curves are those of the cold coil of the datasheet"))
        self.hot_coil.toggled.connect(self._changed)
        # the floor of the room is not part of the cabinet: it comes beside the edges of the front
        # on the graph of the baffle step and never into the response itself
        self.floor_bounce = QCheckBox(tr("Show what the floor of the room does"))
        self.floor_bounce.setToolTip(tr("The floor sends a copy of the sound up to the listener, "
                                        "a little way behind the direct sound; where the two meet "
                                        "the level peaks and dips. That is what the room does, not "
                                        "what the cabinet does, so the line comes beside the edges "
                                        "of the front and stays out of the response"))
        self.floor_bounce.toggled.connect(self._changed)
        self.floor_source = self._spin("floor_source", decimals=2, suffix=" m")
        self.floor_source.setSpecialValueText(tr("as the cabinet stands"))
        self.floor_source.setToolTip(tr("How high the middle of the drivers is above the floor; 0 "
                                        "takes the cabinet of the fields standing on the floor "
                                        "with its front down"))
        self.floor_ear = self._spin("floor_ear", decimals=2, suffix=" m")
        self.floor_ear.setToolTip(tr("How high the ears of the listener are above the floor"))
        self.floor_absorb = self._spin("floor_absorb", decimals=1, suffix=" dB")
        self.floor_absorb.setToolTip(tr("How much of the level a floor takes from the copy that "
                                        "bounces off it; thick carpet a good few dB, bare concrete "
                                        "almost nothing"))
        self.floor_note = note("")
        self.floor_source_label = QLabel(tr("Driver above the floor"))
        self.floor_ear_label = QLabel(tr("Ear above the floor"))
        self.floor_absorb_label = QLabel(tr("Floor absorption"))
        lay.addRow(tr("Air temperature"), self.air_temp)
        lay.addRow(tr("Humidity"), self.air_hum)
        lay.addRow(tr("Air pressure"), self.air_press)
        lay.addRow(self.air_note)
        lay.addRow(tr("Extra cone mass"), self.added_mass)
        lay.addRow(tr("Listening distance"), self.distance_m)
        lay.addRow(self.floor_bounce)
        lay.addRow(self.floor_source_label, self.floor_source)
        lay.addRow(self.floor_ear_label, self.floor_ear)
        lay.addRow(self.floor_absorb_label, self.floor_absorb)
        lay.addRow(self.floor_note)
        lay.addRow(tr("Cable length"), self.cable_len)
        lay.addRow(tr("Cable cross-section"), self.cable_mm2)
        lay.addRow(self.cable_note)
        lay.addRow(self.hot_coil)
        return page

    def _show_room(self):
        """What the air of the room and the cable of the fields do to the model."""
        air = sa.Air(self.air_temp.value(), self.air_hum.value(), self.air_press.value())
        self.air_note.setText(tr("The model calculates with {c} m/s and {rho} kg/m3 of "
                                 "air.").format(c=f"{air.c:.1f}", rho=f"{air.rho:.3f}"))
        ohm = sb.cable_resistance(self.cable_len.value(), self.cable_mm2.value())
        self.cable_note.setText(tr("That cable costs {ohm} Ω between the amplifier and the "
                                   "cabinet.").format(ohm=f"{ohm:.2f}")
                                if ohm > 0 else tr("The cabinet hangs directly on the "
                                                   "amplifier."))

    def _show_floor(self, room: bool):
        """The fields of the floor of the room: a cabinet that stands in a room has them.

        The floor is not part of the cabinet, so the line under the check box says so plainly and
        the three fields of the bounce only come when that line is asked for.
        """
        self.floor_bounce.setVisible(room)
        self.floor_note.setVisible(room)
        self.floor_note.setText(tr("What the floor of the room does is not what the cabinet does: "
                                   "its line comes beside the edges of the front and stays out of "
                                   "the response."))
        on = room and self.floor_bounce.isChecked()
        for label, box in ((self.floor_source_label, self.floor_source),
                           (self.floor_ear_label, self.floor_ear),
                           (self.floor_absorb_label, self.floor_absorb)):
            label.setVisible(on)
            box.setVisible(on)

    def _spin(self, field, decimals=2, suffix=" mm"):
        """A number box with the range and the default of its field."""
        default, lo, hi, step = FIELDS[field]
        if isinstance(default, int):
            box = QSpinBox()
            box.setRange(int(lo), int(hi))
            box.setSingleStep(int(step))
            box.setSuffix(suffix)
            box.setValue(int(default))
        else:
            box = QDoubleSpinBox()
            box.setDecimals(decimals)
            box.setRange(lo, hi)
            box.setSingleStep(step)
            box.setSuffix(suffix)
            box.setValue(float(default))
        box.valueChanged.connect(self._changed)
        return box

    def _combo(self, field) -> QComboBox:
        box = QComboBox()
        for data, label in CHOICES[field][1]:
            box.addItem(label, data)
        box.currentIndexChanged.connect(self._changed)
        return box

    def _pick_qtc(self, index: int):
        """One of the four Qtc of a sealed box, straight into the field."""
        value = self.qtc_preset.itemData(index)
        if value is not None and value >= 0:
            self.qtc.setValue(float(value))

    def _sync_qtc_preset(self, *_args):
        """The quick choice shows the Qtc that stands in the field, or nothing at all."""
        index = self.qtc_preset.findData(round(self.qtc.value(), 3))
        self.qtc_preset.setCurrentIndex(max(0, index))

    def _box_changed(self, *_args):
        """A horn-loaded top is built round a driver that was made for a horn: when the hand
        picks that cabinet type, take the first midbass Volura knows, unless one is already
        standing in the field. A sealed box has no port, so a measured impedance goes with it."""
        if str(self.box.currentData()) == "sealed" and self._box_zma is not None:
            self._clear_box_zma()
        if self._sync or not is_horn_top(str(self.box.currentData())):
            return
        driver = self._chosen_driver()
        if driver is not None and driver.kind == "midbass":
            return
        want = next((d.name for d in all_drivers() if d.kind == "midbass"), "")
        row = self.driver.findData(want) if want else -1
        if row >= 0:
            self.driver.setCurrentIndex(row)

    def _buttons(self) -> QHBoxLayout:
        """The two ways out, like the box dialog: the worksheet or the 3D model."""
        row = QHBoxLayout()
        row.addStretch(1)
        self.b_sheet = QPushButton(tr("On Worksheet"))
        self.b_sheet.setToolTip(tr("Put the panels on the worksheet and arrange them on the "
                                   "sheet automatically"))
        self.b_model = QPushButton(tr("Preview in 3D"))
        self.b_model.setToolTip(tr("Put the cabinet in the model with dummy drivers, the mounted "
                                   "waveguide of a top and the printed pieces that fit the bed"))
        self.b_hardware = QPushButton(tr("Print hardware..."))
        self.b_hardware.setToolTip(tr("Put the corner protectors and the feet of this cabinet on "
                                      "the print bed, next to the model"))
        self.b_cancel = QPushButton(tr("Cancel"))
        self.b_sheet.clicked.connect(lambda checked=False: self._choose(self.SHEET))
        self.b_model.clicked.connect(lambda checked=False: self._choose(self.MODEL))
        self.b_hardware.clicked.connect(self._print_hardware)
        self.b_cancel.clicked.connect(self.reject)
        if getattr(self.win, "make_cabinet_hardware", None) is None:
            # the dialog opened on its own, with no window to put the hardware in
            self.b_hardware.setEnabled(False)
            self.b_hardware.setToolTip(tr("Open the cabinet dialog in the program window to "
                                          "print the hardware there"))
        for button in (self.b_sheet, self.b_model, self.b_hardware, self.b_cancel):
            row.addWidget(button)
        return row

    # ------------------------------------------------------------------ the answers
    def _answers(self) -> QVBoxLayout:
        """The curves, what is wrong with them, and what has to be sawn."""
        col = QVBoxLayout()
        self.graph_tabs = QTabBar()
        self.graph_tabs.setExpanding(False)
        for _key, label, _unit in GRAPHS:
            self.graph_tabs.addTab(label)
        self.graph_tabs.setAccessibleName(tr("Curves of the cabinet"))
        self.graph_tabs.currentChanged.connect(self._draw)
        col.addWidget(self.graph_tabs)
        self.graph = ResponseGraph()
        col.addWidget(self.graph, 1)
        self.top_graph = TopResponseGraph()
        col.addWidget(self.top_graph, 1)
        self.top_curve = TopCurveGraph()
        col.addWidget(self.top_curve, 1)
        self.graph_note = note("")
        col.addWidget(self.graph_note)
        out_row = QHBoxLayout()
        self.b_export = QPushButton(tr("Export FRD/ZMA…"))
        self.b_export.setToolTip(tr("Write the curves of this cabinet to the files a simulator "
                                    "wants: the level on axis and the impedance at the terminals, "
                                    "and for a top also both branches of the crossover"))
        self.b_export.clicked.connect(self._export_curves)
        self.export_note = note("")
        self.export_note.setWordWrap(True)
        out_row.addWidget(self.b_export)
        out_row.addWidget(self.export_note, 1)
        col.addLayout(out_row)
        col.addWidget(self._reference_box())
        col.addWidget(self._advice_box())
        self.warn_note = note("")
        col.addWidget(self.warn_note)
        col.addWidget(self._result_tabs())
        return col

    def _advice_box(self) -> QWidget:
        """The ports that do fit, with a button for every one of them."""
        self.advice = QWidget()
        lay = QVBoxLayout(self.advice)
        lay.setContentsMargins(0, 0, 0, 0)
        self.advice_text = note("")
        self.advice_text.setStyleSheet(f"font-weight: bold; color: "
                                       f"{theme.color('warn')};")
        lay.addWidget(self.advice_text)
        self.advice_buttons = QHBoxLayout()
        lay.addLayout(self.advice_buttons)
        self.advice.setVisible(False)
        return self.advice

    # ------------------------------------------------------------------ the references
    REF_SHOWN, REF_COLOR, REF_NAME, REF_WHERE = range(4)

    def _reference_box(self) -> QWidget:
        """The designs the user keeps: the button that adds one and the list of them."""
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        row = QHBoxLayout()
        self.b_ref_keep = QPushButton(tr("Keep as reference"))
        self.b_ref_keep.setToolTip(tr("Draw the cabinet of the fields behind the curves of every "
                                      "graph, in a colour of its own; the list keeps six"))
        self.b_ref_keep.clicked.connect(self._keep_reference)
        self.refs_note = note("")
        row.addWidget(self.b_ref_keep)
        row.addWidget(self.refs_note, 1)
        lay.addLayout(row)
        self.refs = QTableWidget(0, 4)
        self.refs.setHorizontalHeaderLabels(("", "", tr("Reference"), ""))
        self.refs.verticalHeader().setVisible(False)
        self.refs.verticalHeader().setDefaultSectionSize(26)
        self.refs.setSelectionMode(QAbstractItemView.NoSelection)
        self.refs.setEditTriggers(QAbstractItemView.DoubleClicked
                                  | QAbstractItemView.EditKeyPressed)
        self.refs.setMaximumHeight(104)
        for col, width in enumerate((26, 28, 10, 140)):
            self.refs.setColumnWidth(col, width)
        self.refs.horizontalHeader().setSectionResizeMode(self.REF_NAME, QHeaderView.Stretch)
        self.refs.itemChanged.connect(self._reference_changed)
        lay.addWidget(self.refs)
        self.refs_box = box
        self.refs.setVisible(False)     # the button is always there; the list once it has rows
        return box

    def _reference_buttons(self, i: int) -> QWidget:
        """The two hands of a row: this design back in the fields, or this design away."""
        row = QWidget()
        lay = QHBoxLayout(row)
        lay.setContentsMargins(2, 0, 2, 0)
        lay.setSpacing(4)
        load = QPushButton(tr("Load"))
        load.setToolTip(tr("Fill every field with what this design stored"))
        load.clicked.connect(lambda checked=False, n=i: self._load_reference(n))
        gone = QPushButton(tr("Remove"))
        gone.setToolTip(tr("Take this design out of the list"))
        gone.clicked.connect(lambda checked=False, n=i: self._remove_reference(n))
        lay.addWidget(load)
        lay.addWidget(gone)
        return row

    def _keep_reference(self):
        """The cabinet of the fields joins the list; the seventh replaces the one oldest."""
        options = self.options()
        ref = Reference(self._reference_name(options), options)
        self._set_references(list(self._refs) + [ref])

    def _load_reference(self, i: int):
        """A kept design back in the fields, every option of it exactly as it was stored."""
        if 0 <= i < len(self._refs):
            self._apply_options(self._refs[i].options)
            self._recompute()

    def _remove_reference(self, i: int):
        """One design out of the list; the colours of the ones behind it move up with it."""
        if 0 <= i < len(self._refs):
            self._set_references([r for j, r in enumerate(self._refs) if j != i])

    def _set_references(self, refs):
        """The list as it is now: keep it, show it and let the curves of it follow."""
        self._refs = list(refs)[-MAX_REFERENCES:]
        self._save_references()
        self._show_references()
        self._show_compare()
        self._refresh_references()
        self._draw()

    def _load_references(self) -> list:
        """What the setting keeps; nothing at all when it was never written or is rubbish."""
        return from_json(str(qsettings().value(SETTING_REFS, "") or ""))

    def _save_references(self):
        """The list as it stands, so the next cabinet starts with the same references."""
        qsettings().setValue(SETTING_REFS, to_json(self._refs))
        qsettings().sync()

    def _reference_name(self, options: dict) -> str:
        """The three a cabinet is known by: the driver, the kind of box and the air it got."""
        box = str(options.get("box") or "")
        label = next((str(text) for key, text in BOX_CHOICES if str(key) == box), box)
        name = f"{options.get('driver') or ''} - {label}".strip(" -")
        vb = float(getattr(self._design, "vb", 0.0) or 0.0)
        fb = float(getattr(self._design, "fb", 0.0) or 0.0)
        if vb > 0:
            name = f"{name} - {vb:.1f} l"
            if fb > 0 and box != "sealed":         # a sealed box has no tuning
                name = f"{name} / {fb:.1f} Hz"
        return name.strip(" -") or tr("cabinet")

    def _reference_curves(self, i: int) -> tuple:
        """The curves of the design on place i, and the reason there are none."""
        if 0 <= i < len(self._ref_curves):
            return self._ref_curves[i]
        return {}, ""

    def _reference_series(self) -> list:
        """The designs that are drawn now: their name, their colour and their curves."""
        out = []
        for i, ref in enumerate(self._refs):
            curves, _why = self._reference_curves(i)
            if ref.visible and curves:
                out.append((ref.name, reference_color(i), curves))
        return out

    def _reference_words(self) -> str:
        """Under the graph: which colour is which kept design."""
        return "   ".join(f'<span style="color:{colour}">&#9644;</span> {name}'
                          for name, colour, _curves in self._reference_series())

    def _set_graph_note(self, words: str):
        """The line under the graph: what the curve means, and what the colours are."""
        self.graph_note.setText("  ".join(t for t in (words, self._reference_words()) if t))

    def _show_references(self):
        """The list: a box to show it, its colour, its name, and what is wrong with it."""
        problems = []
        self._renaming = True
        try:
            self.refs.setRowCount(0)
            for i, ref in enumerate(self._refs):
                _curves, why = self._reference_curves(i)
                if why:
                    problems.append(f"{ref.name}: {why}")
                r = self.refs.rowCount()
                self.refs.insertRow(r)
                shown = QTableWidgetItem()
                shown.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
                shown.setCheckState(Qt.Checked if ref.visible else Qt.Unchecked)
                shown.setToolTip(tr("Draw this design behind the curves"))
                self.refs.setItem(r, self.REF_SHOWN, shown)
                self.refs.setItem(r, self.REF_COLOR,
                                  QTableWidgetItem(swatch(reference_color(i), 14), ""))
                name = QTableWidgetItem(ref.name)
                if why:
                    name.setToolTip(why)
                    name.setForeground(QColor(theme.color("muted")))
                    name.setFlags(Qt.ItemIsEnabled)
                else:
                    name.setToolTip(tr("Double-click to give this design another name"))
                self.refs.setItem(r, self.REF_NAME, name)
                self.refs.setCellWidget(r, self.REF_WHERE, self._reference_buttons(r))
        finally:
            self._renaming = False
        self.refs_note.setText("<br>".join(
            f'<span style="color:{theme.color("warn")}">{text}</span>' for text in problems))
        self.refs.setVisible(bool(self._refs))

    def _reference_changed(self, item):
        """A click in the list: the box says whether the design is drawn, and a name that is
        typed is the user's own word for it; an empty one is no name and goes back."""
        if self._renaming or item.column() not in (self.REF_SHOWN, self.REF_NAME):
            return
        if not 0 <= item.row() < len(self._refs):
            return
        ref = self._refs[item.row()]
        if item.column() == self.REF_SHOWN:
            ref.visible = item.checkState() == Qt.Checked
        else:
            name = str(item.text()).strip()
            if name == ref.name:
                return
            if not name:
                self._show_references()
                return
            ref.name = name
        self._save_references()
        self._show_compare()
        self._draw()

    def _apply_options(self, options: dict):
        """A stored design back in the fields: every option of it, exactly as it was kept."""
        o = dict(options or {})
        self._sync = True
        try:
            if "driver" in o:
                self.fill_drivers(str(o["driver"] or ""))
            if "cd" in o:
                self.fill_cds(str(o["cd"] or ""))
            if "pr_radiator" in o:
                self.fill_radiators(str(o["pr_radiator"] or ""))
            for field in CHOICE_BOXES:
                if field in o:
                    self._set_data(getattr(self, field), o[field])
            for field in FLAGS:
                if field in o:
                    getattr(self, field).setChecked(bool(o[field]))
            for field in NUMBER_BOXES:
                if field in o:
                    _set_number(getattr(self, field), o[field])
            self._measured = {field: None for field, _kind in MEASURED}
            for field, _kind in MEASURED:
                # what was measured belongs to the design as much as the driver does; the name of
                # the file is not kept with a reference, only the curve itself
                curve = curve_of(o, field)
                if curve:
                    self._measured[field] = ("", smeas.curve_to_json(curve))
            self._show_measured()
            self._port_kind_changed()
        finally:
            self._sync = False
        self._show_room()
        self._timer.stop()          # the fields are filled: one recomputation is enough

    def _refresh_references(self):
        """The curves of the kept designs, which are not kept as curves but computed again.

        A reference costs as much to work out as the cabinet of the fields does, so six of them
        are far too much to do on the GUI thread; the model runs in the background and an answer
        about a list that changed in the meantime is thrown away. The numbers of the "Compare"
        tab come from the same run, so a design is never computed twice.
        """
        seq = self._refs_seq = self._refs_seq + 1
        wanted = [dict(ref.options) for ref in self._refs]
        if not wanted:
            self._ref_curves = []
            self._ref_compare = []
            self._show_references()
            self._show_compare()
            return

        def work(_report):
            out = []
            for options in wanted:
                got = reference_curves(options)
                out.append((got[0], got[1], compare_rows(options, got)))
            return out

        def answer(found):
            if not background.alive(self) or seq != self._refs_seq:
                return              # the dialog is gone, or the list already went on
            self._ref_curves = [(curves, why) for curves, why, _rows in found]
            self._ref_compare = [rows for _curves, _why, rows in found]
            self._show_references()
            self._show_compare()
            self._draw()

        self._refs_job = background.run(
            None, work, text=tr("Computing the references…"), can_cancel=False,
            show_dialog=False, on_done=answer, on_error=lambda _error: None)

    def _result_tabs(self) -> QTabWidget:
        """The numbers of the cabinet and the panels to saw, on two pages."""
        tabs = QTabWidget()
        self.summary = QTableWidget(0, 2)
        self.summary.setHorizontalHeaderLabels((tr("Item"), tr("Value")))
        self.summary.verticalHeader().setVisible(False)
        self.summary.setEditTriggers(QTableWidget.NoEditTriggers)
        self.summary.setColumnWidth(0, 160)
        self.summary.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.summary)
        tabs.addTab(page, tr("Summary"))
        self._mode_cab = None            # the cabinet the table of notes was worked out for
        self.modes = QTableWidget(0, 9)
        self.modes.setHorizontalHeaderLabels((tr("Hz"), tr("Numbers"), tr("Kind"), tr("Axis"),
                                             tr("Cone"), tr("Mouth"), tr("Out"), tr("Heard"),
                                             tr("In the band")))
        self.modes.verticalHeader().setVisible(False)
        self.modes.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.modes.setEditTriggers(QTableWidget.NoEditTriggers)
        for col, width in enumerate((58, 66, 80, 74, 56, 58, 56, 60, 82)):
            self.modes.setColumnWidth(col, width)
        for col in range(9):
            if col != 3:
                self.modes.horizontalHeader().setSectionResizeMode(col, QHeaderView.ResizeToContents)
        self.modes.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        for col, tip in ((4, tr("how much of this note the cone of the driver drives")),
                         (5, tr("how much of it the mouth of the box lets out")),
                         (6, tr("the widest way out the note has: the mouth of the box where it "
                                "has one that couples, and the cone of the driver always")),
                         (7, tr("the two of them multiplied: what the box really rings with"))):
            head = self.modes.horizontalHeaderItem(col)
            if head is not None:
                head.setToolTip(tip)
        self.modes_note = note("")
        self.mode_map = ModeMapWidget()
        self.mode_map.setToolTip(tr("The pressure of the note that is selected in the table: the "
                                    "two cuts of the box, the nodes where it is nil, the cone, "
                                    "the mouths and the places where its air moves fastest"))
        self.modes.itemSelectionChanged.connect(self._show_mode_map)
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.modes, 1)
        lay.addWidget(self.mode_map)
        lay.addWidget(self.modes_note)
        self._modes_tab = tabs.addTab(page, tr("Standing waves"))
        self._arrangement_tab = tabs.addTab(self._arrangement_page(), tr("Arrangement"))
        self._costs_tab = tabs.addTab(self._costs_page(), tr("Costs"))
        self._build_tab = tabs.addTab(self._build_page(), tr("Build order"))
        self.cuts = QTableWidget(0, 6)
        self.cuts.setHorizontalHeaderLabels((tr("Panel"), tr("Width"), tr("Height"),
                                            tr("Thickness"), tr("Qty"), tr("Note")))
        self.cuts.verticalHeader().setVisible(False)
        self.cuts.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.cuts.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.cuts.setEditTriggers(QTableWidget.NoEditTriggers)
        for col, width in enumerate((110, 70, 70, 70, 40, 210)):
            self.cuts.setColumnWidth(col, width)
        self.cuts.horizontalHeader().setSectionResizeMode(5, QHeaderView.Stretch)
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.cuts, 1)
        row = QHBoxLayout()
        self.b_copy = QPushButton(tr("Copy"))
        self.b_copy.setToolTip(tr("Put the cut list on the clipboard, with a tab between the "
                                  "columns, so it is a table in a spreadsheet"))
        self.copy_note = note("")
        self.b_copy.clicked.connect(self._copy_cuts)
        row.addWidget(self.b_copy)
        row.addWidget(self.copy_note, 1)
        lay.addLayout(row)
        tabs.addTab(page, tr("Cut list"))
        self.compare = QTableWidget(0, 1)
        self.compare.verticalHeader().setVisible(False)
        self.compare.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.compare.setEditTriggers(QTableWidget.NoEditTriggers)
        self.compare.setColumnWidth(0, 150)
        self.compare.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.compare.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.compare, 1)
        lay.addWidget(note(tr("This cabinet beside the designs you kept; hide a reference in the "
                              "list and its column disappears.")))
        tabs.addTab(page, tr("Compare"))
        self.parts = QTableWidget(0, 7)
        self.parts.setHorizontalHeaderLabels((tr("Branch"), tr("Position"), tr("What"),
                                             tr("Design value"), tr("Order"), tr("Detail"),
                                             tr("Rating")))
        self.parts.verticalHeader().setVisible(False)
        self.parts.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.parts.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.parts.setEditTriggers(QTableWidget.NoEditTriggers)
        for col, width in enumerate((90, 70, 110, 90, 90, 110, 70)):
            self.parts.setColumnWidth(col, width)
        self.parts.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.parts, 1)
        row = QHBoxLayout()
        self.b_copy_parts = QPushButton(tr("Copy parts list"))
        self.b_copy_parts.setToolTip(tr("Put the parts of the crossover on the clipboard, with "
                                        "a tab between the columns, so it is a table in a "
                                        "spreadsheet"))
        self.parts_note = note("")
        self.b_copy_parts.clicked.connect(self._copy_parts)
        row.addWidget(self.b_copy_parts)
        row.addWidget(self.parts_note, 1)
        lay.addLayout(row)
        self._parts_tab = tabs.addTab(page, tr("Parts"))
        self.diagram_warning = note("")
        self.diagram_warning.setVisible(False)
        self.diagram = CrossoverDiagram()
        self.shop = QTableWidget(0, 6)
        self.shop.setHorizontalHeaderLabels(shop_head())
        self.shop.verticalHeader().setVisible(False)
        self.shop.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.shop.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.shop.setEditTriggers(QTableWidget.NoEditTriggers)
        self.shop.setMinimumHeight(70)
        head = self.shop.horizontalHeader()
        for col in range(5):                # as wide as the longest text, the header included
            head.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        head.setSectionResizeMode(5, QHeaderView.Stretch)
        # not just "On Worksheet": the dialog has that button already, for the panels
        self.b_diagram = QPushButton(tr("Diagram on Worksheet"))
        self.b_diagram.setToolTip(tr("Put the wiring diagram of the crossover on the worksheet, "
                                     "beside the panels of the cabinet"))
        self.b_diagram.clicked.connect(self._place_diagram)
        self.b_copy_shop = QPushButton(tr("Copy shop list"))
        self.b_copy_shop.setToolTip(tr("Put the shop list of the crossover on the clipboard, "
                                       "with a tab between the columns, so it is a table in a "
                                       "spreadsheet"))
        self.b_copy_shop.clicked.connect(self._copy_shop)
        self.shop_note = note("")
        row = QHBoxLayout()
        row.addWidget(self.b_diagram)
        row.addWidget(self.b_copy_shop)
        row.addWidget(self.shop_note, 1)
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.diagram_warning)
        lay.addWidget(self.diagram, 5)
        lay.addWidget(self.shop, 2)
        lay.addLayout(row)
        self._diagram_tab = tabs.addTab(page, tr("Crossover diagram"))
        self.section = HornSectionGraph()
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.section, 1)
        lay.addWidget(note(tr("The horn cut through the middle: the air of the folds in blue "
                              "and the wood between them in brown.")))
        self._section_tab = tabs.addTab(page, tr("Horn section"))
        tabs.setMaximumHeight(RESULT_TAB_H)
        self.result_tabs = tabs
        return tabs

    def _arrangement_page(self) -> QWidget:
        """The Arrangement page: how several subs stand, and what that does in front of them and
        behind.

        A sub box is close to omnidirectional below about 150 Hz, so a row of them sends as much
        bass behind as in front - onto the stage and back into the room - unless they are placed,
        delayed and turned round against each other.  That is what `speaker_array` works out and
        what this page shows: the curve of the front to the back, the pattern in the horizontal
        plane and the table of what the DSP has to do with every box.
        """
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self.arr_layout = self._combo("arr_layout")
        self.arr_layout.setToolTip(tr("How the subs stand: side by side and in step, one behind "
                                      "the other and delayed, or a group in front with one box "
                                      "behind it facing the stage"))
        self.arr_n = self._spin("arr_n", decimals=0, suffix="")
        self.arr_n.setToolTip(tr("How many boxes the arrangement holds; a cardioid counts the "
                                 "boxes in front and adds the one behind them"))
        self.arr_spacing = self._spin("arr_spacing", decimals=0, suffix=" mm")
        self.arr_spacing.setToolTip(tr("The spacing between the boxes, centre to centre; 0 takes "
                                       "the spacing of the arrangement itself"))
        self.b_arr_default = QPushButton(tr("Default"))
        self.b_arr_default.setToolTip(tr("Fill in the spacing of the rule: the wavelength of the "
                                         "target over twice the number of boxes for an end-fire "
                                         "row, the depth of the cabinet for a cardioid"))
        self.b_arr_default.clicked.connect(self._arrangement_default)
        self.arr_target = self._spin("arr_target", decimals=0, suffix=" Hz")
        self.arr_target.setToolTip(tr("The frequency the arrangement is aimed at; the delay, the "
                                      "polarity and the gain of the rule are worked out for it"))
        for label, widget in ((tr("Layout"), self.arr_layout), (tr("Boxes"), self.arr_n),
                              (tr("Spacing"), self.arr_spacing), (tr("Target"), self.arr_target)):
            row.addWidget(QLabel(label))
            row.addWidget(widget)
        row.addWidget(self.b_arr_default)
        row.addStretch(1)
        lay.addLayout(row)
        graphs = QHBoxLayout()
        self.arr_graph = ArrayGraph()
        self.arr_polar = PolarPlot()
        graphs.addWidget(self.arr_graph, 1)
        graphs.addWidget(self.arr_polar)
        lay.addLayout(graphs)
        self.arr_settings = QTableWidget(0, len(sarr.SETTINGS_HEAD))
        self.arr_settings.setHorizontalHeaderLabels(sarr.SETTINGS_HEAD)
        self.arr_settings.verticalHeader().setVisible(False)
        self.arr_settings.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.arr_settings.setEditTriggers(QTableWidget.NoEditTriggers)
        for col, width in enumerate((40, 78, 78, 62, 74, 58, 66)):
            self.arr_settings.setColumnWidth(col, width)
        head = self.arr_settings.horizontalHeader()
        for col in range(len(sarr.SETTINGS_HEAD)):
            head.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        head.setSectionResizeMode(3, QHeaderView.Stretch)
        self.b_arr_copy = QPushButton(tr("Copy"))
        self.b_arr_copy.setToolTip(tr("Put the table of the arrangement on the clipboard, with a "
                                      "tab between the columns, so it is a table in a spreadsheet "
                                      "and the numbers can be typed into the DSP from it"))
        self.b_arr_copy.clicked.connect(self._copy_arrangement)
        bottom = QHBoxLayout()
        bottom.addWidget(self.b_arr_copy)
        self.arr_note = note("")
        bottom.addWidget(self.arr_note, 1)
        lay.addWidget(self.arr_settings, 1)
        lay.addLayout(bottom)
        return page

    def _arrangement_boxes(self) -> tuple:
        """The boxes of the arrangement on this page, and the speed of sound of the air this
        cabinet is calculated in.

        The spacing of the field is the spacing, and 0 in it is the spacing of the rule; the depth
        of the cabinet is what the rear box of a cardioid stands behind, so a design that cannot be
        worked out simply has no depth and the rule falls back on a quarter wavelength.
        """
        design = self._design
        c = sarr.sound_speed(design)
        boxes = sarr.build(str(self.arr_layout.currentData()), int(self.arr_n.value()),
                           self.arr_spacing.value() / 1000.0, float(self.arr_target.value()), c,
                           sarr.depth_mm(design))
        return boxes, c

    def _arrangement_default(self):
        """Default: the spacing of the rule into the field, so that the hand can nudge it from
        there."""
        _boxes, c = self._arrangement_boxes()
        spacing = sarr.default_spacing(str(self.arr_layout.currentData()),
                                       float(self.arr_target.value()), c,
                                       sarr.depth_mm(self._design), int(self.arr_n.value()))
        self.arr_spacing.setValue(round(1000.0 * spacing))

    def _copy_arrangement(self):
        """Copy: the table of the arrangement on the clipboard, a tab between the columns."""
        boxes, _c = self._arrangement_boxes()
        QApplication.clipboard().setText(sarr.settings_text(sarr.settings(boxes)))
        self._hint(tr("The arrangement of the subs is on the clipboard."))

    def _costs_page(self) -> QWidget:
        """The Costs page: what the cabinet is bought with - the boards, the screws, the glue,
        the damping, the terminal plate and the drivers - at the prices the hand fills in.

        The rows are the ones `speaker_kit.shopping` works out for this cabinet; the unit
        prices can be typed over, and what is typed replaces the price of that thing in the
        settings of the dialog, so the next cabinet starts at these prices too.
        """
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self.kit_sheet = self._combo("kit_sheet")
        self.kit_sheet.setToolTip(tr("The boards the shop sells that the panels are laid out "
                                     "on"))
        self.b_kit_reset = QPushButton(tr("Reset prices"))
        self.b_kit_reset.setToolTip(tr("Take the prices back to the ones Volura starts with"))
        self.b_kit_reset.clicked.connect(self._kit_reset)
        row.addWidget(QLabel(tr("Board")))
        row.addWidget(self.kit_sheet)
        row.addStretch(1)
        row.addWidget(self.b_kit_reset)
        lay.addLayout(row)
        self.costs = QTableWidget(0, 5)
        self.costs.setHorizontalHeaderLabels((tr("Item"), tr("Qty"), tr("Unit"),
                                              tr("Unit price"), tr("Total")))
        self.costs.verticalHeader().setVisible(False)
        self.costs.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.costs.cellChanged.connect(self._kit_price_edited)
        head = self.costs.horizontalHeader()
        for col in range(5):                # as wide as the longest text, the header included
            head.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        head.setSectionResizeMode(0, QHeaderView.Stretch)
        self.b_kit_copy = QPushButton(tr("Copy"))
        self.b_kit_copy.setToolTip(tr("Put the shopping list on the clipboard, with a tab "
                                      "between the columns, so it is a table in a spreadsheet"))
        self.b_kit_copy.clicked.connect(self._kit_copy)
        bottom = QHBoxLayout()
        bottom.addWidget(self.b_kit_copy)
        self.kit_note = note("")
        bottom.addWidget(self.kit_note, 1)
        self.kit_total = note("")
        bottom.addWidget(self.kit_total)
        lay.addWidget(self.costs, 1)
        lay.addLayout(bottom)
        return page

    def _build_page(self) -> QWidget:
        """The Build order page: the steps of the assembly on the left, the text of the step
        that is selected above the exploded picture of the panels it places, and the whole
        order for the clipboard under them.

        The steps come from `speaker_build.steps` for this cabinet and the picture from
        `speaker_build.exploded`, so the page says nothing of its own about the order.
        """
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        self._build_steps = []                    # the steps the list is filled from
        self._build_design = None                 # the design they were worked out for
        self.build_list = QListWidget()
        self.build_list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.build_list.setToolTip(tr("The steps of the assembly, in the order it is built; the "
                                      "last one mounts the drivers"))
        self.build_list.setMinimumWidth(170)
        self.build_list.currentRowChanged.connect(self._show_step)
        self.build_text = QLabel("")
        self.build_text.setWordWrap(True)
        self.build_text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.build_text.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.build_view = ExplodedView()
        self.build_view.setToolTip(tr("The panels that are placed up to and including the step "
                                      "that is selected, each moved clear of the others"))
        side = QVBoxLayout()
        side.addWidget(self.build_text)
        side.addWidget(self.build_view, 1)
        row = QHBoxLayout()
        row.addWidget(self.build_list, 2)
        row.addLayout(side, 3)
        lay.addLayout(row, 1)
        bottom = QHBoxLayout()
        self.b_build_copy = QPushButton(tr("Copy steps"))
        self.b_build_copy.setToolTip(tr("Put the build order on the clipboard, numbered, one "
                                        "step per block of text"))
        self.b_build_copy.clicked.connect(self._build_copy)
        bottom.addWidget(self.b_build_copy)
        bottom.addStretch(1)
        lay.addLayout(bottom)
        return page

    def _kit_design(self):
        """The design `speaker_kit` prices for this cabinet: a box is its own design, and a top
        is the woofer box it stands on - that is the wood of a top, the waveguide being printed
        and the crossover electronics.  A horn is no box of one board and has no design for
        `speaker_kit` to price, so this gives None for it and the page has nothing to show."""
        design = self._design
        if isinstance(design, sb.Design):
            return design
        if isinstance(design, st.Design):
            return st.box_design(design)
        return None

    def _kit_price_keys(self, design, rows) -> list:
        """The key in `speaker_kit.DEFAULT_PRICES` of every row of the shopping list, in its
        own order: the boards of the material of the design first, then the screws, the glue,
        the damping the box asks for, the terminal plate and the drivers."""
        board = ("sheet_mdf" if str(getattr(design, "material", "") or "birch") == "mdf"
                 else "sheet_birch")
        keys = [board] * len(speaker_kit.sheets(design, str(self.kit_sheet.currentData())))
        keys += ["screw", "glue_100ml"]
        damp = sb.damping(design)
        if damp["kind"] == "fill":
            keys.append("fill_litre")
        elif float(damp["area"]) > 0.0:
            keys.append("lining_m2")
        keys += ["terminal", "driver"]
        return (keys + [""] * len(rows))[:len(rows)]

    def _show_costs(self):
        """The Costs page: one row per thing to buy at the prices that stand in the dict, and
        under it the boards the panels are packed on and what the list costs.  A horn is no box
        of one board and `speaker_kit` has no design to price for it, so the page says so; when
        the fields ask for no cabinet there is no list and the page is cleared, like the rest of
        them."""
        self.costs.setRowCount(0)
        self.kit_note.setText("")
        self.kit_total.setText("")
        if self._design is None:
            self.b_kit_copy.setEnabled(False)
            return
        sheet = str(self.kit_sheet.currentData())
        try:
            design = self._kit_design()           # a top is priced as its woofer box
            if design is None:                    # a horn is no box of one board
                self.kit_note.setText(tr("There are no costs to show for this cabinet."))
                self.b_kit_copy.setEnabled(False)
                return
            rows = speaker_kit.shopping(design, self._kit_prices, sheet)
            keys = self._kit_price_keys(design, rows)
            groups = speaker_kit.sheets(design, sheet)
        except Exception as e:                    # the model must never crash the dialog
            self.kit_note.setText(tr("The costs could not be worked out: {error}")
                                  .format(error=e))
            self.b_kit_copy.setEnabled(False)
            return
        self.costs.blockSignals(True)
        for row, key in zip(rows, keys):
            r = self.costs.rowCount()
            self.costs.insertRow(r)
            for col, text in enumerate((str(row["item"]), f"{row['qty']:g}", str(row["unit"]))):
                item = QTableWidgetItem(str(text))
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                self.costs.setItem(r, col, item)
            price = QTableWidgetItem(f"€ {float(row['unit_price']):.2f}")
            price.setData(Qt.UserRole, key)
            self.costs.setItem(r, 3, price)
            item = QTableWidgetItem(f"€ {float(row['total']):.2f}")
            item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            self.costs.setItem(r, 4, item)
        self.costs.blockSignals(False)
        words = [tr("{n} sheet(s) of {t} mm {material}, {w} % waste").format(
                     n=group["sheets"], t=f"{group['thickness']:g}",
                     material=group["material"], w=round(group["waste_pct"]))
                 for group in groups]
        self.kit_note.setText("\n".join(words))
        money = f"€ {speaker_kit.total(rows):.2f}"
        if float(self._kit_prices.get("driver", 0.0)) == 0.0:
            self.kit_total.setText(tr("Total {money} (drivers not priced)").format(money=money))
        else:
            self.kit_total.setText(tr("Total {money}").format(money=money))
        self.b_kit_copy.setEnabled(bool(rows))

    def _show_build(self):
        """The Build order page: one row per step of the assembly, the last one selected, so
        the page opens on the drivers and the terminal plate.

        The design is the one the Costs page works with - a top is built as its woofer box -
        and a horn, which is no box of boards, gets the generic order `speaker_build` gives a
        kind it does not index.  When the fields ask for no cabinet the page is cleared, like
        the rest of them; an order that cannot be worked out says so and keeps the tab.
        """
        keep = self.build_list.currentRow()     # the step the user is reading stays on screen
        self._build_steps = []
        self.build_list.clear()
        self.build_text.setText("")
        self.build_view.set_solids((), tr("Nothing to draw yet."))
        self.b_build_copy.setEnabled(False)
        design = self._kit_design()
        if design is None:
            design = self._design          # a horn: no boards, but still an order to follow
        if design is None:
            return
        try:
            steps = speaker_build.steps(design)
        except Exception:                  # the model must never crash the dialog
            steps = []
        if not steps:
            self.build_text.setText(tr("There is no build order for this cabinet."))
            return
        self._build_steps = list(steps)
        self._build_design = design
        for step in steps:
            self.build_list.addItem(QListWidgetItem(f'{step["n"]}. {step["title"]}'))
        row = keep if 0 <= keep < len(steps) else len(steps) - 1
        self.build_list.setCurrentRow(row)
        self._show_step(row)
        self.b_build_copy.setEnabled(True)

    def _show_step(self, row: int):
        """The text of one step of the build order and the exploded picture of the panels it
        places; a row that is not there shows nothing."""
        if not 0 <= row < len(self._build_steps):
            self.build_text.setText("")
            self.build_view.set_solids((), tr("Nothing to draw yet."))
            return
        step = self._build_steps[row]
        self.build_text.setText(str(step["text"]))
        try:
            solids = speaker_build.exploded(self._build_design, int(step["n"]))
        except Exception:                  # a step the design does not have: no picture
            solids = []
        self.build_view.set_solids(solids)

    def _build_copy(self):
        """Copy: the build order on the clipboard, numbered, one step per block of text."""
        if not self._build_steps:
            return
        QApplication.clipboard().setText(speaker_build.steps_text(self._build_steps))
        self._hint(tr("The build order is on the clipboard."))

    def _kit_price_edited(self, row: int, col: int):
        """The hand typed a price into the table: it takes the place of the price of that
        thing from now on, and the list is priced again with it."""
        if col != 3:
            return
        item = self.costs.item(row, 3)
        key = str(item.data(Qt.UserRole) or "") if item is not None else ""
        if key not in speaker_kit.DEFAULT_PRICES:
            return
        try:
            price = max(0.0, float(item.text().replace("€", "").replace(",", ".").strip()))
        except ValueError:                    # not a price: the old one stands again
            text = f"€ {float(self._kit_prices.get(key, 0.0)):.2f}"
            self.costs.blockSignals(True)
            item.setText(text)
            self.costs.blockSignals(False)
            return
        self._kit_prices[key] = price
        self._recompute()

    def _kit_reset(self):
        """Reset prices: the defaults back into the list, and into the settings when the
        dialog closes."""
        self._kit_prices = dict(speaker_kit.DEFAULT_PRICES)
        self._recompute()

    def _kit_copy(self):
        """Copy: the shopping list on the clipboard, a tab between the columns."""
        design = self._kit_design()
        if design is None:
            return
        rows = speaker_kit.shopping(design, self._kit_prices, str(self.kit_sheet.currentData()))
        QApplication.clipboard().setText(speaker_kit.as_text(rows))
        self._hint(tr("The costs of the cabinet are on the clipboard."))

    # ------------------------------------------------------------------ remembering
    def _restore(self):
        """What was chosen the last time this dialog was open."""
        self._sync = True
        try:
            for field in CHOICE_BOXES:
                box = getattr(self, field)
                box.setCurrentIndex(max(0, box.findData(_choice(field, CHOICES[field][1]))))
            for field in NUMBER_BOXES:
                getattr(self, field).setValue(_number(field))
            for field, start in FLAGS.items():
                getattr(self, field).setChecked(flag(SETTING + field, start))
            if qsettings().value(SETTING + "cabinet_space") is None:
                # the free space a cabinet used to have a yes or no of is the place it stands in
                # now, so a box that was in free air stays there
                self.cabinet_space.setCurrentIndex(max(
                    0, self.cabinet_space.findData(
                        "free" if flag(SETTING + "free_space", False) else "floor")))
            self._touched_port = flag(SETTING + "port_touched", False)
            self._kit_prices = _kit_prices()
            self.fill_drivers(str(qsettings().value(SETTING + "driver", "") or ""))
            self.fill_cds(str(qsettings().value(SETTING + "cd", "") or ""))
            self.fill_radiators(str(qsettings().value(SETTING + "pr_radiator", "") or ""))
            if self.win is not None:
                self._default_bed()
            self._port_kind_changed()
            self.dsp_page.set_blocks(dsp_blocks(
                str(qsettings().value(SETTING + "dsp", "") or "")))
            try:
                rate = float(qsettings().value(SETTING + "dsp_fs", sdsp.DEFAULT_FS))
            except (TypeError, ValueError):
                rate = sdsp.DEFAULT_FS       # "geen" in the file of somebody else
            self.dsp_page.set_sample_rate(rate)
            # the values a search found belong to the fields of the last time, and those are
            # exactly the ones that are being filled here, so they stay in force
            self._custom_parts = speaker_optimize.from_text(
                str(qsettings().value(SETTING + "custom_parts", "") or ""))
            # the curves that were measured belong to the drivers that are chosen here, so they
            # come back with them; one that is no curve any more is dropped by the reader. They
            # belong to the curve a search was about, so they are in before its key is taken
            self._measured.update(measured_from_json(
                str(qsettings().value(SETTING_MEASURED, "") or "")))
            self._show_measured()
            self._tuned_at = self._crossover_key() if self._custom_parts else None
            self._show_tune_note()
        finally:
            self._sync = False

    def _default_bed(self):
        """The bed of the printer in the three printing fields, as long as nothing was chosen."""
        q = qsettings()
        if any(q.value(SETTING + field) is not None
               for field in ("bed_w", "bed_d", "bed_h")):
            return
        bed = getattr(getattr(self.win, "settings", None), "bed_size", None)
        try:
            sizes = [float(v) for v in bed]
        except (TypeError, ValueError):
            return
        if len(sizes) != 3:
            return
        for box, value in zip((self.bed_w, self.bed_d, self.bed_h), sizes):
            if box.minimum() <= value <= box.maximum():
                box.setValue(value)

    def fill_drivers(self, want: str = ""):
        """The list of drivers: the datasheets, a line, then the ones the user added."""
        drivers = all_drivers()
        known = len(known_drivers())
        self.driver.blockSignals(True)
        self.driver.clear()
        for i, driver in enumerate(drivers):
            if i == known and known:
                self.driver.insertSeparator(self.driver.count())
            self.driver.addItem(driver.label, driver.name)
            row = self.driver.count() - 1
            self.driver.setItemData(row, i >= known, OWN_ROLE)
            self.driver.setItemData(row, driver.brand, BRAND_ROLE)
            self.driver.setItemData(row, driver.size_inch, SIZE_ROLE)
        row = self.driver.findData(want)
        if row < 0:
            row = max(0, self.driver.findData(default_driver().name))
        self.driver.setCurrentIndex(row)
        self.driver.blockSignals(False)
        self._driver_changed()

    def remember(self):
        """Keep what was chosen, so the next cabinet starts where this one stopped."""
        o = self.options()
        q = qsettings()
        for field in FLAGS:
            q.setValue(SETTING + field, bool(o[field]))
        for field in CHOICE_BOXES:
            q.setValue(SETTING + field, str(o[field]))
        for field in NUMBER_BOXES:
            q.setValue(SETTING + field, float(o[field]))
        q.setValue(SETTING + "driver", str(o["driver"]))
        q.setValue(SETTING + "cd", str(o["cd"]))
        q.setValue(SETTING + "pr_radiator", str(o["pr_radiator"]))
        q.setValue(SETTING + "port_touched", bool(self._touched_port))
        q.setValue(SETTING + "dsp", json.dumps(self.dsp_page.blocks()))
        q.setValue(SETTING + "kit_prices", json.dumps(self._kit_prices))
        q.setValue(SETTING + "dsp_fs", float(self.dsp_page.sample_rate()))
        q.setValue(SETTING + "custom_parts", speaker_optimize.to_text(self._custom_parts))
        q.setValue(SETTING_MEASURED, measured_to_json(self._measured))
        q.sync()

    # ------------------------------------------------------------------ what is asked
    def options(self) -> dict:
        """What stands in the fields, as ``design_from_options`` and the window want it."""
        o = {field: getattr(self, field).value() for field in NUMBER_BOXES}
        for field in CHOICE_BOXES:
            o[field] = getattr(self, field).currentData()
        for field in FLAGS:
            o[field] = getattr(self, field).isChecked()
        o["driver"] = str(self.driver.currentData() or "")
        o["cd"] = str(self.cd.currentData() or "")
        o["pr_radiator"] = str(self.pr_radiator.currentData() or "")
        o["mode"] = self.mode
        o["dsp"] = self.dsp_page.blocks()
        o["dsp_fs"] = self.dsp_page.sample_rate()
        o["kit_prices"] = dict(self._kit_prices)
        if self._custom_parts:
            # the values a search found for this crossover; nothing in the fields changes them,
            # a field that moves the curve takes them away again
            o["custom_parts"] = dict(self._custom_parts)
        for field, _kind in MEASURED:
            # what was measured of a driver replaces the model of it; what rides along is the
            # compact text of the curve, so a kept design keeps the measurement with it
            got = self._measured.get(field)
            if got:
                o[field] = got[1]
        return o

    def design(self):
        """The cabinet of the fields as it is really built; the last one when it cannot be."""
        if self._design is not None:
            return self._design
        o = self.options()
        return built_design(design_from_options(o), o.get("bp_alignment", "automatic"))

    def warnings(self) -> list:
        """What is wrong with the cabinet of the fields, as sentences."""
        return list(self._warnings)

    def curves(self) -> dict | None:
        """The response dict of the cabinet, or None when it cannot be computed."""
        return self._curves

    # ------------------------------------------------------------------ the drivers
    def _chosen_driver(self) -> Driver | None:
        row = self.driver.currentIndex()
        if row < 0:
            return None
        return find_driver(str(self.driver.itemData(row) or ""), extra=user_drivers())

    def _show_driver_buttons(self):
        """Edit and Remove are only for a driver the user added himself."""
        row = self.driver.currentIndex()
        some = row >= 0 and bool(self.driver.itemData(row, Qt.UserRole + 1))
        self.b_edit.setEnabled(some)
        self.b_remove.setEnabled(some)

    def _driver_changed(self, *_args):
        """The line under the list: what the datasheet of this driver says."""
        self._show_driver_buttons()
        driver = self._chosen_driver()
        if driver is None:
            self.driver_note.setText(tr("no datasheet known"))
            self.ebp_note.setText("")
            self._changed()
            return
        self.driver_note.setText(
            tr("Xmax {xmax} mm, {vas} litre, {spl} dB SPL. {source}").format(
                xmax=f"{driver.xmax:g}", vas=f"{driver.vas:g}", spl=f"{driver.spl:g}",
                source=driver.source or tr("no datasheet known")))
        self.ebp_note.setText(ebp_note(driver))
        want = "sub" if driver.kind == "sub" else "bass"
        if not self._sync and self.kind.currentData() != want:
            self._set_data(self.kind, want)
        self._changed()

    def _add_driver(self):
        """Add: the data of a driver of your own, kept under speaker_drivers."""
        dlg = DriverEditDialog(self, Driver(name=tr("New driver")))
        if dlg.exec() != QDialog.Accepted:
            return
        driver = dlg.driver()
        if self._keep(driver, user_drivers()):
            self.fill_drivers(driver.name)

    def _edit_driver(self):
        """Edit: one of your own drivers back in the fields of the driver dialog."""
        name = str(self.driver.currentData() or "")
        drivers = user_drivers()
        here = [i for i, d in enumerate(drivers) if d.name == name]
        if not here:
            return
        i = here[0]
        dlg = DriverEditDialog(self, drivers[i])
        if dlg.exec() != QDialog.Accepted:
            return
        driver = dlg.driver()
        others = [d for j, d in enumerate(drivers) if j != i]
        if self._keep(driver, others):
            self.fill_drivers(driver.name)

    def _keep(self, driver: Driver, others: list) -> bool:
        """Add a driver to the list of the user and keep it; False when the name is taken."""
        if find_driver(driver.name, extra=others) is not None:
            QMessageBox.warning(self, tr("Driver"),
                                tr("There is already a driver called {name}.").format(
                                    name=driver.name))
            return False
        save_user_drivers(list(others) + [driver])
        self._changed()
        return True

    def _remove_driver(self):
        """Remove: one of your own drivers away again; a choice that used it falls back."""
        name = str(self.driver.currentData() or "")
        drivers = user_drivers()
        keep = [d for d in drivers if d.name != name]
        if len(keep) == len(drivers):
            return
        answer = QMessageBox.question(self, tr("Remove driver"),
                                      tr("Remove {name} from the drivers?").format(name=name))
        if answer != QMessageBox.Yes:
            return
        save_user_drivers(keep)
        self.fill_drivers(defaults()["driver"])
        self._changed()

    # ------------------------------------------------------------------ the radiators
    def fill_radiators(self, want: str = ""):
        """The list of radiators: none, the driver itself, the built-in ones, then the own ones."""
        radiators = all_radiators()
        known = len(known_radiators())
        self.pr_radiator.blockSignals(True)
        self.pr_radiator.clear()
        self.pr_radiator.addItem(tr("no radiator"), "")
        self.pr_radiator.addItem(tr("the size of the driver"), PR_FROM_DRIVER)
        self.pr_radiator.insertSeparator(self.pr_radiator.count())
        for i, radiator in enumerate(radiators):
            if i == known and known:
                self.pr_radiator.insertSeparator(self.pr_radiator.count())
            self.pr_radiator.addItem(radiator.label, radiator.name)
            row = self.pr_radiator.count() - 1
            self.pr_radiator.setItemData(row, i >= known, OWN_ROLE)
            self.pr_radiator.setItemData(row, radiator.brand, BRAND_ROLE)
            self.pr_radiator.setItemData(row, radiator.size_inch, SIZE_ROLE)
        row = self.pr_radiator.findData(want)
        if row < 0:
            row = self.pr_radiator.findData(defaults()["pr_radiator"])
        self.pr_radiator.setCurrentIndex(max(0, row))
        self.pr_radiator.blockSignals(False)
        self._radiator_changed()

    def _chosen_radiator(self) -> PassiveRadiator | None:
        row = self.pr_radiator.currentIndex()
        if row < 0:
            return None
        return find_radiator(str(self.pr_radiator.itemData(row) or ""), extra=user_radiators())

    def _show_radiator_buttons(self):
        """Edit and Remove are only for a radiator the user added himself."""
        row = self.pr_radiator.currentIndex()
        some = (row >= 0 and bool(self.pr_radiator.itemData(row, Qt.UserRole + 1))
                and self.pr_radiator.isEnabled())
        self.b_pr_edit.setEnabled(some)
        self.b_pr_remove.setEnabled(some)

    def _radiator_changed(self, *_args):
        """The line under the list: what this radiator is, and its data in the physics fields."""
        self._show_radiator_buttons()
        if self.pr_radiator.currentData() == PR_FROM_DRIVER:
            self.pr_data.setText(tr("the size of the driver"))
            self._changed()
            return
        radiator = self._chosen_radiator()
        if radiator is None:
            self.pr_data.setText(tr("no radiator"))
            self._changed()
            return
        self.pr_data.setText(radiator_note(radiator))
        if not self._sync:
            # the sheet in the fields of the box, which stay free to correct
            _set_number(self.pr_sd_cm2, radiator.sd)
            _set_number(self.pr_mms, radiator.mms)
            _set_number(self.pr_vas, radiator.vas)
            _set_number(self.pr_qms, radiator.qms or sb.PR_QMS_DEFAULT)
            _set_number(self.pr_xmax, radiator.xmax)
        self._changed()

    def _add_radiator(self):
        """Add: the data of a radiator of your own, kept under speaker_radiators."""
        dlg = RadiatorEditDialog(self, PassiveRadiator(name=tr("New radiator")))
        if dlg.exec() != QDialog.Accepted:
            return
        radiator = dlg.radiator()
        if self._keep_radiator(radiator, user_radiators()):
            self.fill_radiators(radiator.name)

    def _edit_radiator(self):
        """Edit: one of your own radiators back in the fields of the radiator dialog."""
        name = str(self.pr_radiator.currentData() or "")
        radiators = user_radiators()
        here = [i for i, r in enumerate(radiators) if r.name == name]
        if not here:
            return
        i = here[0]
        dlg = RadiatorEditDialog(self, radiators[i])
        if dlg.exec() != QDialog.Accepted:
            return
        radiator = dlg.radiator()
        others = [r for j, r in enumerate(radiators) if j != i]
        if self._keep_radiator(radiator, others):
            self.fill_radiators(radiator.name)

    def _keep_radiator(self, radiator: PassiveRadiator, others: list) -> bool:
        """Add a radiator to the list of the user and keep it; False when the name is taken."""
        if find_radiator(radiator.name, extra=others) is not None:
            QMessageBox.warning(self, tr("Radiator"),
                                tr("There is already a radiator called {name}.").format(
                                    name=radiator.name))
            return False
        save_user_radiators(list(others) + [radiator])
        self._changed()
        return True

    def _remove_radiator(self):
        """Remove: one of your own radiators away again; the choice falls back to none."""
        name = str(self.pr_radiator.currentData() or "")
        radiators = user_radiators()
        keep = [r for r in radiators if r.name != name]
        if len(keep) == len(radiators):
            return
        answer = QMessageBox.question(self, tr("Remove radiator"),
                                      tr("Remove {name} from the radiators?").format(name=name))
        if answer != QMessageBox.Yes:
            return
        save_user_radiators(keep)
        self.fill_radiators(defaults()["pr_radiator"])
        self._changed()

    # ------------------------------------------------------------------ the horn drivers
    def fill_cds(self, want: str = ""):
        """The list of horn drivers: the known values, a line, then the ones of the user."""
        drivers = all_cds()
        known = len(st.known_cd())
        self.cd.blockSignals(True)
        self.cd.clear()
        for i, driver in enumerate(drivers):
            if i == known and known:
                self.cd.insertSeparator(self.cd.count())
            self.cd.addItem(driver.label, driver.name)
            self.cd.setItemData(self.cd.count() - 1, i >= known, Qt.UserRole + 1)
        row = self.cd.findData(want)
        if row < 0:
            row = max(0, self.cd.findData(st.default_cd().name))
        self.cd.setCurrentIndex(row)
        self.cd.blockSignals(False)
        self._cd_changed()

    def _chosen_cd(self) -> CompressionDriver | None:
        row = self.cd.currentIndex()
        if row < 0:
            return None
        return st.find_cd(str(self.cd.itemData(row) or ""), extra=user_cds())

    def _show_cd_buttons(self):
        """Edit and Remove are only for a horn driver the user added himself."""
        row = self.cd.currentIndex()
        some = row >= 0 and bool(self.cd.itemData(row, Qt.UserRole + 1))
        self.b_cd_edit.setEnabled(some)
        self.b_cd_remove.setEnabled(some)

    def _cd_changed(self, *_args):
        """The line under the list of horn drivers: what the data of this one say."""
        self._show_cd_buttons()
        cd = self._chosen_cd()
        if cd is None:
            self.cd_note.setText(tr("no data known"))
            self._changed()
            return
        self.cd_note.setText(
            tr("exit {exit} mm, {sens} dB SPL, {min} and up").format(
                exit=f"{cd.exit_mm:g}", sens=f"{cd.sens:g}",
                min=f"{cd.f_min:g} Hz" if cd.f_min > 0 else tr("unknown")))
        self._changed()

    def _add_cd(self):
        """Add: the data of a horn driver of your own, kept under speaker_cds."""
        dlg = CompressionDriverEditDialog(self, CompressionDriver(name=tr("New driver")))
        if dlg.exec() != QDialog.Accepted:
            return
        cd = dlg.driver()
        if self._keep_cd(cd, user_cds()):
            self.fill_cds(cd.name)

    def _edit_cd(self):
        """Edit: one of your own horn drivers back in the fields of the driver dialog."""
        name = str(self.cd.currentData() or "")
        drivers = user_cds()
        here = [i for i, d in enumerate(drivers) if d.name == name]
        if not here:
            return
        i = here[0]
        dlg = CompressionDriverEditDialog(self, drivers[i])
        if dlg.exec() != QDialog.Accepted:
            return
        cd = dlg.driver()
        others = [d for j, d in enumerate(drivers) if j != i]
        if self._keep_cd(cd, others):
            self.fill_cds(cd.name)

    def _keep_cd(self, cd: CompressionDriver, others: list) -> bool:
        """Add a horn driver to the list of the user and keep it; False when the name is taken."""
        if st.find_cd(cd.name, extra=others) is not None:
            QMessageBox.warning(self, tr("Horn driver"),
                                tr("There is already a driver called {name}.").format(
                                    name=cd.name))
            return False
        save_user_cds(list(others) + [cd])
        self._changed()
        return True

    def _remove_cd(self):
        """Remove: one of your own horn drivers away again; the choice falls back."""
        name = str(self.cd.currentData() or "")
        drivers = user_cds()
        keep = [d for d in drivers if d.name != name]
        if len(keep) == len(drivers):
            return
        answer = QMessageBox.question(self, tr("Remove driver"),
                                      tr("Remove {name} from the drivers?").format(name=name))
        if answer != QMessageBox.Yes:
            return
        save_user_cds(keep)
        self.fill_cds(st.default_cd().name)
        self._changed()

    # ------------------------------------------------------------------ the measurements
    def _load_measured(self, field: str):
        """One curve that was measured off the disk: the file, the curve in it and its name.

        What a file says replaces what Volura models of that driver - the level, the phase and the
        load of the crossover alike - so this is the one door through which the measurement of
        somebody else comes into the model. A file that holds no curve is said and changes nothing.
        """
        title, pattern, reader = MEASURED_KINDS[dict(MEASURED)[field]]
        path, _filter = QFileDialog.getOpenFileName(
            self, title, "", tr("Measurement files") + f" ({pattern});;"
            + tr("All files") + " (*)")
        if not path:
            return
        try:
            curve = reader(Path(path))
        except (OSError, ValueError) as e:       # a file that is not there, rows that are no curve
            QMessageBox.warning(self, tr("Measured curve"), str(e))
            return
        self._set_measured(field, Path(path).name, smeas.curve_to_json(curve))

    def _set_measured(self, field: str, name: str = "", text: str = ""):
        """One measured curve in the list, with the file it came from; empty text is none."""
        self._measured[field] = (str(name), str(text)) if text else None
        self._show_measured()
        self._changed()

    def _clear_measured(self, side: str):
        """The models of one driver back: everything that was measured of it is forgotten."""
        for field in MEASURED_DRIVERS[side]:
            self._measured[field] = None
        self._show_measured()
        self._changed()

    def _show_measured(self):
        """The names of what was measured, under the buttons that loaded them."""
        for line, side in ((self.w_meas_note, "woofer"), (self.c_meas_note, "cd")):
            words = []
            for field in MEASURED_DRIVERS[side]:
                got = self._measured.get(field)
                if got:
                    word = st.measured_word(field)
                    words.append(f"{word}: {got[0]}" if got[0] else word)
            line.setText(", ".join(words))
        self.b_w_clear.setEnabled(any(self._measured.get(field)
                                      for field in MEASURED_DRIVERS["woofer"]))
        self.b_c_clear.setEnabled(any(self._measured.get(field)
                                      for field in MEASURED_DRIVERS["cd"]))

    # ------------------------------------------------------------------ the measurements of the box
    def _load_box_frd(self):
        """The response of the built box as it was measured: the file, the curve and the note."""
        title, pattern, reader = MEASURED_KINDS["frd"]
        path, _filter = QFileDialog.getOpenFileName(
            self, title, "", tr("Measurement files") + f" ({pattern});;"
            + tr("All files") + " (*)")
        if not path:
            return
        try:
            curve = reader(Path(path))
        except (OSError, ValueError) as e:       # a file that is not there, rows that are no curve
            QMessageBox.warning(self, tr("Measured curve"), str(e))
            return
        self._set_box_frd(curve)

    def _set_box_frd(self, curve):
        """A measured curve on the response graph, beside the model of this cabinet."""
        self._box_frd = smeas.normalize(curve) or None
        self._draw()

    def _load_box_zma(self):
        """The impedance of the built box as it was measured: the file, the curve and the advice."""
        title, pattern, reader = MEASURED_KINDS["zma"]
        path, _filter = QFileDialog.getOpenFileName(
            self, title, "", tr("Measurement files") + f" ({pattern});;"
            + tr("All files") + " (*)")
        if not path:
            return
        try:
            curve = reader(Path(path))
        except (OSError, ValueError) as e:       # a file that is not there, rows that are no curve
            QMessageBox.warning(self, tr("Measured curve"), str(e))
            return
        self._set_box_zma(curve)

    def _set_box_zma(self, curve):
        """A measured curve on the impedance graph, with the advice about the port behind it."""
        self._box_zma = smeas.normalize(curve) or None
        self._draw()

    def _clear_box_zma(self):
        """The measured curves away again: the graphs show the model on its own."""
        if self._box_zma is None and self._box_frd is None:
            return
        self._box_zma = None
        self._box_frd = None
        self._draw()

    def _measured_impedance(self):
        """The measured |Z| on the frequency grid of the design, ohm, and nothing outside the
        band the instrument saw: a value the measurement never took is not a fact."""
        curve = self._box_zma
        if not curve or self._curves is None:
            return None
        f = np.asarray(self._curves["freqs"], dtype=float)
        xf = np.asarray(curve["f"], dtype=float)
        ohm = np.asarray(curve["ohm"], dtype=float)
        mag = np.interp(np.log10(f), np.log10(xf), ohm)
        inside = (f >= xf[0]) & (f <= xf[-1])
        return np.where(inside, mag, np.nan)

    def _box_response_shift(self) -> float:
        """dB the measured response is shifted to the model of this cabinet: the gap between the
        means of the two over the band. A measurement is taken at another distance and at another
        drive level than the 1 W and 1 m the model quotes its level at, so what is compared is the
        shape and the offset is what the level was measured at."""
        curve = self._box_frd
        if not curve or self._curves is None:
            return 0.0
        model = np.asarray(self._curves["spl"], dtype=float)
        model = model - np.asarray(self._curves.get("filter_db", 0), dtype=float)
        return smeas.response_offset(np.asarray(self._curves["freqs"], dtype=float), model, curve)

    def _measured_response(self):
        """The measured level on the frequency grid of the design, dB, and nothing outside the
        band the instrument saw: a value the measurement never took is not a fact.

        The curve is shifted by ``_box_response_shift`` to the model, so that the two lines on the
        graph differ in the shape of the box and not in the level it was measured at.
        """
        curve = self._box_frd
        if not curve or self._curves is None:
            return None
        f = np.asarray(self._curves["freqs"], dtype=float)
        xf = np.asarray(curve["f"], dtype=float)
        db = np.asarray(curve["db"], dtype=float)
        mag = np.interp(np.log10(f), np.log10(xf), db)
        inside = (f >= xf[0]) & (f <= xf[-1])
        return np.where(inside, mag + self._box_response_shift(), np.nan)

    def _box_response_words(self) -> str:
        """Under the response graph: where the low end of the measured box really is."""
        curves = self._curves
        db = self._measured_response()
        if curves is None or db is None:
            return ""
        keep = np.isfinite(db)
        f3 = smeas.f3_of(np.asarray(curves["freqs"], dtype=float)[keep], db[keep])
        if f3 is None:
            return tr("The measured curve does not drop 3 dB below 200 Hz.")
        return tr("Measured -3 dB at {m} Hz, designed {d} Hz (the measured curve is shifted "
                  "{o} dB to the model between 200 and 500 Hz).").format(
                      m=round(f3, 1), d=round(_band_edges(curves)[0], 1),
                      o=round(self._box_response_shift(), 1))

    def _box_tuning_words(self) -> str:
        """Under the impedance graph: the tuning the box measures and what to do with the port."""
        tuning = smeas.tuning_from_impedance(self._box_zma)
        if not tuning.get("ok"):
            return str(tuning.get("note") or "")
        design = self._design
        if not isinstance(design, sb.Design) or design.box != "vented" or design.fb <= 0:
            return tr("The measured tuning is {f} Hz.").format(f=round(tuning["fb"], 1))
        advice = sb.port_advice(design, tuning["fb"])
        words = tr("Measured tuning {fb_m} Hz, designed {fb_d} Hz: make the port {n} mm "
                   "{what} ({l} mm).").format(
                       fb_m=round(tuning["fb"], 1), fb_d=round(advice["fb_design"], 1),
                       n=round(abs(advice["change_mm"]), 1),
                       what=tr("longer") if advice["change_mm"] >= 0 else tr("shorter"),
                       l=round(advice["lphys_new"], 1))
        if advice["too_short"]:
            words += (f' <span style="color:{theme.color("warn")}">'
                      + tr("That makes the port shorter than nothing: it does not fit in this "
                           "box; a wider port or a bigger box would tune it there.")
                      + "</span>")
        elif advice["too_long"]:
            words += (f' <span style="color:{theme.color("warn")}">'
                      + tr("That tube is longer than this box can hold; the port does not fit.")
                      + "</span>")
        return words

    def _export_curves(self):
        """The curves of this cabinet as the files a loudspeaker program reads.

        The hand chooses the folder and the names follow the cabinet, so the files of the cabinets
        of a project keep apart in one folder. A cabinet that cannot be computed writes nothing.
        """
        folder = QFileDialog.getExistingDirectory(self, tr("Folder for the curves"))
        if not folder:
            return
        options = self.options()
        try:
            files = curve_files(options, curve_stem(self._reference_name(options)))
        except ValueError as e:               # the cabinet of the fields cannot be built
            self.export_note.setText(str(e))
            return
        written = []
        try:
            for name, (kind, f, values, phase) in files.items():
                writer = smeas.write_frd if kind == "frd" else smeas.write_zma
                writer(Path(folder) / name, f, values, phase)
                written.append(name)
        except (OSError, ValueError) as e:    # a folder that cannot be written, a curve of nonsense
            self.export_note.setText(str(e))
            return
        self.export_note.setText(tr("{n} files are written to {folder}.").format(
            n=len(written), folder=Path(folder).name or folder))

    # ------------------------------------------------------------------ the fields
    def _set_data(self, box, data):
        """Choose an entry of a combo box by its data."""
        row = box.findData(data)
        if row >= 0:
            box.setCurrentIndex(row)

    def _port_kind_changed(self, *_args):
        """A slot is always one port and a corner port always four; the note says what it is."""
        entry = _port_entry(self.port_kind.currentData())
        lo, hi = int(entry["count"][0]), int(entry["count"][1])
        was = self._sync               # this also answers while another fill is running
        self._sync = True
        try:
            self.port_count.setRange(lo, hi)
            if not lo <= self.port_count.value() <= hi:
                self.port_count.setValue(lo)
        finally:
            self._sync = was
        self.port_note.setText(str(entry["note"]))
        self._enable_fields()

    def _watch_port(self):
        """Open the window with the air of the port of this cabinet, or say why there is none.

        A top has no port of its own: the air to watch is the air of the box its woofer lives in,
        so that is the design the window is given. The window is modeless and keeps its run in a
        thread of its own, so this dialog stays open and alive while the port is worked out and
        while it moves; one at a time, and the last one asked for is the one that stays.
        """
        try:
            design = self.design()
            if isinstance(design, st.Design):
                design = st.box_design(design)
            pfr.port_shape(design)               # says in words whether there is a port to run
        except ValueError as e:
            QMessageBox.warning(self, tr("The air in the port"), str(e))
            return
        old = getattr(self, "_port_flow", None)
        if old is not None:
            old.reject()                         # stops the run of the window that goes
            old.deleteLater()
        self._port_flow = window = port_flow_window.PortFlowDialog(self, design)
        window.show()
        window.raise_()
        window.activateWindow()

    def _watch_horn(self):
        """Open the window with the air of this horn, or say why there is none to run.

        The window is modeless and keeps its run in a thread of its own, so this dialog stays
        open and alive while the horn is worked out and while the air moves; one at a time, and
        the last one asked for is the one that stays.
        """
        try:
            design = self.design()
            if not isinstance(design, sh.Design):
                raise ValueError(tr("This cabinet is no horn, so there is no air of a horn to "
                                    "watch."))
            hfr.horn_shape(design)               # says in words whether there is a horn to run
        except ValueError as e:
            QMessageBox.warning(self, tr("The air in the horn"), str(e))
            return
        old = getattr(self, "_horn_flow", None)
        if old is not None:
            old.reject()                         # stops the run of the window that goes
            old.deleteLater()
        self._horn_flow = window = port_flow_window.HornFlowDialog(self, design)
        window.show()
        window.raise_()
        window.activateWindow()

    def _enable_fields(self):
        """Only what the chosen box and alignment can use is open for the hand."""
        box = str(self.box.currentData())
        horn = is_horn(box)
        top = is_top(box)
        hl_top = is_horn_top(box)
        bandpass = is_bandpass(box)
        bpk = str(self.bp_kind.currentData())
        sealed = (str(self.top_box.currentData()) if top else box) == "sealed"
        # a passive box is a box of part 1: the top and the two horns have no radiator of their
        # own here, and the fields of the radiator are those of the cabinet page
        passive = box == "passive"
        manual = str(self.alignment.currentData()) == "manual"
        lock = str(self.shape.currentData()) == "lock"
        kind = str(self.port_kind.currentData())
        lo, hi = _port_entry(kind)["count"]
        # the port page only for a box that has a port: not for a sealed box, a box with a
        # radiator, a horn, a top whose woofer box is sealed, and never for a top whose
        # midbass stands on a horn; a bandpass has the ports of its two chambers on its own page
        ported = not horn and not hl_top and not sealed and not passive and not bandpass
        self.tabs.setTabVisible(self._port_tab, ported)
        # the measured impedance is about the tuning of a port, so it belongs to a vented box; the
        # response of the box is about the box as a whole, and the Clear of both goes with it
        self.b_box_zma.setVisible(ported)
        self.b_port_flow.setEnabled(ported)
        self.b_port_flow.setToolTip(
            tr("See the air of this port move on the grid the solver works on, at the speed the "
               "port runs at the power of this cabinet") if ported else
            tr("A sealed box, a horn and a box with a radiator have no port, so there is no air "
               "in a port to watch"))
        self.tabs.setTabVisible(self._passive_tab, passive)
        # a box takes one signal to the amplifier, so the chain of blocks belongs there; a horn
        # and a top filter their two branches their own way and have no room for a third chain
        self.tabs.setTabVisible(self._dsp_tab, not horn and not top and not hl_top
                                and not bandpass)
        if not sealed:
            self._box_pair = None     # the transform of the page has no box to divide out
        self.dsp_page.refresh()
        self.tabs.setTabVisible(self._horn_tab, horn)
        self.b_horn_flow.setEnabled(horn)
        self.tabs.setTabVisible(self._top_tab, top or hl_top)
        self.tabs.setTabVisible(self._hl_top_tab, hl_top)
        self.tabs.setTabVisible(self._bandpass_tab, bandpass)
        # the search plays the two branches of a two-way top against one another; the crossover
        # fields on this page also serve the horn-loaded top, whose model is another one
        self.b_tune.setVisible(top)
        self.b_untune.setVisible(top)
        self.tune_note.setVisible(top)
        # the model of the horn-loaded top does not take the air and the cable yet
        self.tabs.setTabVisible(self._room_tab, not hl_top)
        # only the model of the box takes the hot coil so far
        self.hot_coil.setVisible(not horn and not top and not hl_top and not bandpass)
        pair = str(self.isobaric.currentData()) != "off"
        self.isobaric.setEnabled(not horn and not top and not hl_top and not bandpass)
        self.count.setToolTip(tr("How many isobaric pairs one cabinet holds; a pair is two "
                                 "drivers") if pair
                              else tr("How many of this driver one cabinet holds"))
        self.alignment.setEnabled(not horn)
        self.shape.setEnabled(not horn)
        self.extra.setEnabled(not horn)
        # a recessed front needs the butt joints of a sawn box; a horn has its mouth there
        self.recess.setEnabled(not horn and str(self.joints.currentData()) != "fingers")
        self.qtc.setEnabled(sealed and not horn)
        self.qtc_preset.setEnabled(sealed and not horn)
        self._sync_qtc_preset()
        self.vb.setEnabled(manual and not horn)
        # the tuning of a radiator follows from the grams on it, so the field is not for the hand
        self.fb.setEnabled(manual and not sealed and not horn and not passive)
        self.pr_radiator.setEnabled(passive)
        self.b_pr_add.setEnabled(passive)
        self.pr_side.setEnabled(passive)
        self._show_radiator_buttons()
        self.pr_sd_cm2.setEnabled(passive)
        self.pr_mms.setEnabled(passive)
        self.pr_vas.setEnabled(passive)
        self.pr_qms.setEnabled(passive)
        self.pr_xmax.setEnabled(passive)
        self.pr_count.setEnabled(passive)
        # an alignment of Volura weighs the radiator out itself
        self.pr_added.setEnabled(passive and manual)
        self.lock_width.setEnabled(lock and not horn)
        self.lock_height.setEnabled(lock and not horn)
        self.hipass.setEnabled(self.filters.isChecked())
        self.lowpass.setEnabled(self.filters.isChecked() and not top and not hl_top)
        self.port_kind.setEnabled(not sealed and not horn)
        self.port_count.setEnabled(not sealed and not horn and hi > lo)
        self.port_area.setEnabled(not sealed and not horn)
        self.port_side.setEnabled(not sealed and not horn and kind == "slot")
        self.printed_port.setEnabled(not sealed and not horn and kind == "round")
        if horn:
            front = HORN_BOXES.get(box) == "front"
            self.compression.setEnabled(front)
            self.tap.setEnabled(not front)
            self.vrc.setEnabled(front)
        if hl_top:
            # the midbass of a horn-loaded top stands on a flare and not in a box of its own, so
            # the alignment, the volume and the shape of part 1 do not apply, and neither does
            # the box the woofer of a two-way top lives in
            self.alignment.setEnabled(False)
            self.shape.setEnabled(False)
            self.lock_width.setEnabled(False)
            self.lock_height.setEnabled(False)
            self.vb.setEnabled(False)
            self.fb.setEnabled(False)
            self.top_box.setEnabled(False)
        if bandpass:
            # a bandpass is its two chambers and their ports, all on its own page: what the
            # cabinet page asks - the alignment of a box of part 1, its shape and its single
            # volume and tuning - has nothing to say here
            self.alignment.setEnabled(False)
            self.shape.setEnabled(False)
            self.lock_width.setEnabled(False)
            self.lock_height.setEnabled(False)
            self.qtc.setEnabled(False)
            self.qtc_preset.setEnabled(False)
            self.vb.setEnabled(False)
            self.fb.setEnabled(False)
            self.port_kind.setEnabled(False)
            self.port_count.setEnabled(False)
            self.port_area.setEnabled(False)
            self.port_side.setEnabled(False)
            self.printed_port.setEnabled(False)
            # the rear chamber has a port only in a 6th order, and the horn kind opens its
            # front chamber into a duct instead of a port
            rear = bpk == "6th"
            self.bp_fr.setVisible(rear)
            self.bp_fr_label.setVisible(rear)
            self.bp_ar.setVisible(rear)
            self.bp_ar_label.setVisible(rear)
            horn_mouth = bpk == "horn"
            for widget in (self.bp_length, self.bp_length_label, self.bp_mouth,
                           self.bp_mouth_label):
                widget.setVisible(horn_mouth)
        self.result_tabs.setTabVisible(self._section_tab, horn)
        waves = not horn and not hl_top and not bandpass
        self.result_tabs.setTabVisible(self._modes_tab, waves)
        # a two-way top has one box per branch and no stack to place; a sub, a horn and a box of
        # either of them stand on a stage and are placed as a stack
        arrange = not top and not hl_top
        self.result_tabs.setTabVisible(self._arrangement_tab, arrange)
        self.result_tabs.setTabVisible(self._parts_tab, top or hl_top)
        self.result_tabs.setTabVisible(self._diagram_tab, top)
        # the wiring diagram is drawn to be read and sits above the list of the parts, so a top
        # gets more room in the tab than the tables of a box do; the standing waves page carries
        # the pressure map of the note that is selected under its table, which needs room too
        self.result_tabs.setMaximumHeight(
            DIAGRAM_TAB_H if top else
            (MODES_TAB_H if waves else (ARRANGE_TAB_H if arrange else RESULT_TAB_H)))
        # a top has curves to show too, but only those its response carries: no cone and no
        # port; its sum comes on the graph that draws both branches, the rest as a single line
        key = self._graph_key()
        # a cabinet, of part 1 or of a top, stands on the floor, in free air or free standing,
        # and only the last of those models the edges of its front; a horn and a horn-loaded top
        # keep the yes or no they always had
        room = not horn and not hl_top
        self.cabinet_space.setVisible(room)
        self.cabinet_space_label.setVisible(room)
        self.free_space.setVisible(not room)
        standing = room and str(self.cabinet_space.currentData()) == "edges"
        self._show_floor(room)
        # the floor of the room belongs on the same graph as the edges of the front, so a cabinet
        # that has its floor drawn has that tab open to it as well
        floor = room and self.floor_bounce.isChecked()
        only = (TOP_GRAPHS if (top or hl_top) else HORN_GRAPHS if horn
                else BANDPASS_GRAPHS if bandpass else None)
        for n, (name, _label, _unit) in enumerate(GRAPHS):
            show = (only is None or name in only) and (name != "baffle_db" or standing or floor)
            # only a tab that changes is said to the bar: Qt keeps the wish to lay the tabs out
            # again in one flag, and setTabVisible() on a tab that is as it already is takes that
            # wish away, so the pass that changes nothing - and there is one after every field of
            # the page - leaves the tabs behind the ones that went away where they were, and the
            # tabs that are gone hold an empty stretch in the row as wide as themselves
            if self.graph_tabs.isTabVisible(n) != show:
                self.graph_tabs.setTabVisible(n, show)
        if only is not None and key not in only:
            self.graph_tabs.setCurrentIndex(0)        # a top has no curve of part 1 to show
            key = GRAPHS[0][0]
        self._show_graph(top or hl_top, key)

    def dsp_box_pair(self) -> tuple | None:
        """The resonance and the Q of the sealed box the fields ask for, or None when the
        fields do not give a sealed box of its own.

        A Linkwitz transform divides exactly that pole pair out of the box and puts another one
        in its place, so the page can fill the two numbers in from the cabinet it stands next
        to. It is the box that is really built, so what the button fills in is what the curves
        do - and it comes from the last recomputation, never from a search of its own.
        """
        return self._box_pair

    def _dsp_warnings(self, curves) -> list:
        """The one sentence about a chain that asks for more than the box has to give.

        A boost of more than 3 dB above what the chain leaves at 1 kHz is a wish for level the
        cabinet was not worked out for. Where the curves say that it is the travel of the cone
        or the wattage of the amplifier that gives way, that wish does not bring level: it takes
        the headroom of the box away, and the maximum stays where it was. What the chain does
        is not in the curves of ``speaker_box``, because those already carry the chain.
        """
        chain = tuple(getattr(self._design, "dsp", ()) or ())
        if not chain or curves is None or "max_spl_limit" not in curves:
            return []
        freqs = np.asarray(curves["freqs"], dtype=float)
        keys = np.asarray(curves["max_spl_limit"], dtype=object)
        if keys.shape != freqs.shape or not freqs.size:
            return []
        try:
            h = sdsp.responses(chain, freqs)
        except ValueError:                            # a block that cannot be worked out
            return []
        with np.errstate(divide="ignore", invalid="ignore"):
            over = 20.0 * np.log10(np.abs(h))
        over = over - float(over[int(np.argmin(np.abs(freqs - 1000.0)))])
        cost = (np.isfinite(over) & (over > DSP_BOOST_DB)
                & np.isin(keys.astype(str), ("excursion", "power")))
        if not int(cost.sum()):
            return []                                 # cuts cost nothing, and a boost that the
        n = int(np.argmax(np.where(cost, over, -np.inf)))
        block = boost_block(chain)                    # air of a port holds is none of the box
        if block is None:
            what = tr("the response at {f} Hz").format(f=round(float(freqs[n]), 1))
            db = float(over[n])
        else:
            what = DSP_BOOST_WORDS[str(block["kind"])].format(
                f=round(float(block.get('f', 0.0)), 1))
            db = float(block["gain"])
        return [tr("The DSP chain lifts {what} by {db} dB, and there it is the {limit} of the "
                   "cabinet that gives way: that boost costs headroom instead of level.").format(
            what=what, db=round(db, 1), limit=sb.SPL_LIMITS[str(keys[n])])]

    def _digital_curve(self, key: str):
        """The curve of the graph as the biquads of the chain play it at the rate of the page,
        or None when there is nothing to compare.

        ``speaker_box`` works the blocks out as analog prototypes, which is what the thick line
        of the graph shows; a DSP runs them at one sample rate, and at that rate the same
        blocks are not quite those prototypes any more. The difference is the thin line, and it
        grows towards the top of the band.
        """
        if key != "spl" or self._curves is None:
            return None
        chain = tuple(getattr(self._design, "dsp", ()) or ())
        if not chain:
            return None
        freqs = np.asarray(self._curves["freqs"], dtype=float)
        try:
            dig = sdsp.digital(chain, freqs, self.dsp_page.sample_rate())
            ana = sdsp.responses(chain, freqs)
        except ValueError:                            # a block over the Nyquist frequency
            return None
        with np.errstate(divide="ignore", invalid="ignore"):
            return (np.asarray(self._curves["spl"], dtype=float)
                    + 20.0 * np.log10(np.abs(dig)) - 20.0 * np.log10(np.abs(ana)))

    def _changed(self, *_args):
        """A field is changed: the curves come back, but only when the hand stops moving."""
        if not self._sync and self.sender() in (self.port_kind, self.port_count,
                                                self.port_area):
            self._touched_port = True
        self._keep_tuned()
        self._enable_fields()
        self._show_room()
        self._timer.start()

    def _show_graph(self, top: bool, key: str):
        """Which of the widgets of the graphs shows the chosen curve: the lumped model of part
        1, the summed response of a top, or a single curve of a top on the same wide axis."""
        self.graph.setVisible(not top)
        self.top_graph.setVisible(top and key == "spl")
        self.top_curve.setVisible(top and key != "spl")

    def _graph_key(self) -> str:
        """Which of the graphs is shown now."""
        i = self.graph_tabs.currentIndex()
        return GRAPHS[min(max(0, i), len(GRAPHS) - 1)][0]

    def _graph_unit(self, key: str) -> str:
        """The unit of the axis of one of the graphs."""
        return next(u for k, _label, u in GRAPHS if k == key)

    def _max_spl_words(self) -> str:
        """Under the graph of the maximum: the limit that holds the level down, and where."""
        if self._curves is None or "max_spl_text" not in self._curves:
            return ""
        text = str(self._curves["max_spl_text"])
        if not any(str(k) for k in self._curves.get("max_spl_limit", ())):
            return text     # of this driver nothing is known, so that is what there is to say
        words = tr("The maximum is held down by {what}.").format(what=text)
        if "cold_max_spl" in self._curves:
            words += " " + tr("The dashed curve is the same box with a cold voice coil; how "
                              "far it stands above this one is what the coil of this design "
                              "costs at full power.")
        return words

    def _show_passive(self, design):
        """The line under the fields of the radiator: the tuning its mass gives the box."""
        if str(self.box.currentData()) != "passive" or not isinstance(design, sb.Design):
            return
        if not design.has_radiator:
            self.pr_note.setText(tr("Without the mass and the Vas of a radiator this box is a "
                                    "sealed one."))
            return
        if str(self.alignment.currentData()) == "manual":
            self.pr_note.setText(tr("That radiator tunes this box to {f} Hz.").format(
                f=round(design.pr_fb, 1)))
        else:
            self.pr_note.setText(tr("{what} puts {a} g extra on every radiator ({m} g in "
                                    "all), which tunes this box to {f} Hz.").format(
                                        what=str(sb.ALIGNMENT_LABELS[design.alignment]),
                                        a=round(design.pr_added, 1),
                                        m=round(design.pr_mms + design.pr_added, 1),
                                        f=round(design.pr_fb, 1)))
            # the greyed field shows the grams the alignment weighed out, not "none"
            blocked = self.pr_added.blockSignals(True)
            self.pr_added.setValue(round(design.pr_added, 1))
            self.pr_added.blockSignals(blocked)

    def _show_bandpass(self, design):
        """The line under the fields of the bandpass: the band it plays and the ripple over it."""
        if not isinstance(design, bp.Design):
            self.bp_note.setText("")
            return
        band = bp.bandwidth(design)
        self.bp_note.setText(tr("The pass band is {lo} - {hi} Hz, and the level moves {r} dB "
                                "over it.").format(lo=round(band["f3_lo"]),
                                                   hi=round(band["f3_hi"]),
                                                   r=round(band["ripple"], 1)))

    # ------------------------------------------------------------------ recomputing
    def _recompute(self):
        """The cabinet of the fields: its curves, its warnings and its panels."""
        options = self.options()
        try:
            design, built, curves = design_and_response(options)
            if isinstance(design, bp.Design):
                warns, rows = bpc.warnings(built), bandpass_summary(built)
                cuts, advice, parts = bpc.cut_list(built), [], []
            elif isinstance(design, shl.Design):
                warns, rows = shl.warnings(built), shl.summary(built)
                cuts, advice, parts = shl.cut_list(built), [], shl.elements(built)
            elif isinstance(design, st.Design):
                warns, rows = st.warnings(built), st.summary(built)
                cuts, parts = top_cut_list_rows(built), st.elements(built)
                advice = []
            elif isinstance(design, sh.Design):
                warns, rows = sh.warnings(design), sh.summary(design)
                cuts, advice, parts = sh.cut_list(design), [], []
            else:
                warns, rows = sb.warnings(design), sb.summary(design)
                cuts, parts = sb.cut_list(design), []
                refused = sb.cabinet(design)["port_layout"] == "refused"
                advice = sb.port_options(design) if refused else []
        except ValueError as e:                     # what the fields ask cannot be built
            self._fail(str(e))
            return
        except Exception as e:                      # the model must never crash the dialog
            self._fail(tr("The cabinet could not be computed: {error}").format(error=e))
            return
        self._design = built
        self._box_pair = sealed_pair(built)
        self.box_sketch.set_design(design)
        self._show_passive(built)
        self._show_bandpass(built)
        self._curves = curves
        floor = self._floor_curve()
        if floor is not None:
            # the floor of the room is a line to look at and nothing the design is built with, so
            # it goes in a dict of its own, not in the curves the rest of the dialog works from
            self._curves = dict(curves, floor_db=floor)
        self._parts = parts
        self._warnings = list(warns) + self._dsp_warnings(curves)
        self._cuts = list(cuts)
        self._error = ""
        self._compare = compare_rows(options, (curves, ""), built)
        self._show_summary(rows)
        self._show_modes(built)
        if not isinstance(design, (st.Design, shl.Design)):
            self._show_arrangement()      # a top has one box per branch and no stack to place
        self._show_costs()                # every kind is built from boards that cost something
        self._show_build()                # and put together in an order that is fixed
        self._show_cuts(cuts)
        self._show_compare()
        self._show_parts()
        self._show_advice(advice)
        self._show_warnings(self._warnings)
        self._show_section(design)
        self._show_diagram(built if isinstance(design, st.Design) else None)
        self._show_top(design)
        self._enable_buttons(True)
        self._draw()

    def _floor_curve(self) -> np.ndarray | None:
        """The floor of the room under the cabinet, in dB, for the graph of the baffle step.

        The height the drivers are above the floor is what the cabinet of the fields gives when it
        stands on that floor with its front down, unless the hand puts them somewhere else; the
        listener sits as high as the field for the ears asks and as far away as the listening
        distance says.

        A cabinet that the model lets stand on the floor has the half space of that floor in its
        response already, so the line that is drawn is the bounce minus that help; one in free air
        or one that stands free has counted no floor at all and is drawn with the whole of it.

        Nothing is worked out while the check box of the room stands off, nor for a horn, which
        lives in the space it was cut for and not in a room with a floor.
        """
        box = str(self.box.currentData())
        if (not self.floor_bounce.isChecked() or is_horn(box) or is_horn_top(box)
                or self._curves is None):
            return None
        freqs = np.asarray(self._curves.get("freqs", ()), dtype=float)
        if freqs.size < 2:
            return None
        if self.floor_source.value() > 0.0:
            height = float(self.floor_source.value())
        else:
            try:
                front = (speaker_baffle.for_top(self._design) if isinstance(self._design,
                                                                            st.Design)
                         else speaker_baffle.for_box(self._design))
                height = speaker_baffle.driver_height_mm(front) / 1000.0
            except (ValueError, KeyError, TypeError, AttributeError):
                return None             # a cabinet that cannot be laid out has no height to show
        db = speaker_baffle.floor_bounce_db(
            height, float(self.floor_ear.value()), float(self.distance_m.value()),
            float(self.floor_absorb.value()), freqs)
        if str(self.cabinet_space.currentData()) == "floor":
            db = db - speaker_baffle.HALF_SPACE_DB
        return db

    def _baffle_words(self) -> str:
        """The sentence under the graph of the baffle step, when the floor of the room is on it."""
        if self._curves is None or "floor_db" not in self._curves:
            return ""
        return tr("The blue line is what the edges of the front do; the brown line is what the "
                  "floor of the room does, and that is not part of the response of the cabinet.")

    def _bed(self) -> tuple:
        """The bed the waveguide is printed on, as ``speaker_top.waveguide_pieces`` wants it."""
        return (float(self.bed_w.value()), float(self.bed_d.value()), float(self.bed_h.value()))

    def _waveguide_design(self, design):
        """The design the waveguide of a top is worked out from: a top itself, or the waveguide
        and crossover that a horn-loaded top carries."""
        if isinstance(design, shl.Design):
            return shl.top_design(design)
        if isinstance(design, st.Design):
            return design
        return None

    def _piece_key(self):
        """What the note about the bed depends on: the waveguide, the bed and the joint."""
        design = self._waveguide_design(self._design)
        if design is None:
            return None
        return st.waveguide_key(design) + (self._bed(), str(self.wg_joint.currentData()))

    def _show_top(self, design):
        """The lines under the fields of the Top page: the waveguide and how it prints."""
        self._pieces_timer.stop()
        wg_design = self._waveguide_design(design)
        if wg_design is None:
            self._pieces_key = None
            self.wg_note.setText("")
            self.wg_pieces_note.setText("")
            return
        wg = st.waveguide(wg_design)
        self.wg_note.setText(tr("mouth {w} x {h} mm, {l} mm deep, loading from {f} Hz").format(
            w=round(wg["mouth_w"]), h=round(wg["mouth_h"]), l=round(wg["L"]),
            f=round(st.waveguide_cutoff(wg_design))))
        if self._pieces_key == self._piece_key():
            return                  # what stands on the screen still says this waveguide
        self._pieces_key = None
        self._pieces_text = tr("looking for a place on the bed…")
        self.wg_pieces_note.setText(self._pieces_text)
        self._pieces_timer.start()

    def _ask_pieces(self):
        """Where the waveguide prints is worth seconds of searching: look in the background.

        Only one search runs at a time; when the hand keeps turning a field, the next one
        starts as soon as this one is over, with what the fields say then. An answer about
        another waveguide than the one on the screen is dropped, so it never corrects the hand.
        """
        job = self._pieces_job
        if job is not None and not job.done:
            self._pieces_timer.start()
            return
        self._pieces_job = None
        key = self._piece_key()
        if key is None:
            return
        design, bed = self._waveguide_design(self._design), self._bed()
        if design is None:
            return
        joint = str(self.wg_joint.currentData())
        named = str(self.wg_joint.currentText())

        def work(_report):
            return len(st.waveguide_pieces(design, bed, joint))

        def answer(text, key=key):
            if self._pieces_job is not None and self._pieces_job.done:
                self._pieces_job = None
            if not background.alive(self) or self._piece_key() != key:
                return              # the box is closed, or the hand already went on
            self._pieces_key = key
            self._pieces_text = text
            self.wg_pieces_note.setText(text)

        def done(count, named=named, key=key):
            if count == 1:
                answer(tr("the waveguide fits on the bed whole"), key)
            else:
                answer(tr("{n} pieces on the bed, joined with {joint}").format(
                    n=count, joint=named), key)

        def failed(exc, key=key):
            answer(str(exc), key)

        self._pieces_job = background.run(
            None, work, text=tr("Building the waveguide…"), can_cancel=False,
            show_dialog=False, on_done=done, on_error=failed)

    def _crossover_key(self):
        """What an answer of the search belongs to: everything the curve was worked out from.

        ``speaker_top.parts`` checks the five numbers of the crossover itself a second time, which
        is what keeps an answer of yesterday out of a ladder of today. This is the key of the
        dialog, and it is every field but the chain of the DSP, the mode of the dialog, the prices
        of the Costs page and the answer of a search itself - the values that are in force cannot be
        a reason to drop themselves, and a price is what a thing costs and never touches the curve.
        The box, its filter and the horn driver move the curve of the sum as much as a
        coil does, and a search that is not about that curve has no meaning.
        """
        skip = ("custom_parts", "dsp", "dsp_fs", "mode", "kit_prices")
        return tuple(sorted((str(k), repr(v)) for k, v in self.options().items()
                            if k not in skip))

    def _keep_tuned(self):
        """A field that changes the crossover takes the values of the search away with it.

        The values a search found are the values of one curve; the moment a field moves the box,
        the filter or the horn driver, that curve is another one and the ladder of the books is
        the honest answer again. While the fields are filled by the program nothing is dropped:
        the values and the fields come from the same setting and belong together.
        """
        if self._sync or not self._custom_parts:
            return
        if self._crossover_key() != self._tuned_at:
            self._custom_parts = {}
            self._tuned_at = None
            self._show_tune_note()

    def _tune_words(self, answer) -> str:
        """The sentence under the button: how far the sum is off the curve of these drivers, with
        the values of the books and with the ones the search found."""
        return tr("off the curve of these drivers: {best} dB at its worst and {rms} dB on "
                  "average, against {book} and {book_rms} with the values of the books").format(
                      best=round(answer["max"]["shop"], 1), rms=round(answer["rms"]["shop"], 1),
                      book=round(answer["max"]["book"], 1),
                      book_rms=round(answer["rms"]["book"], 1))

    def _show_tune_note(self):
        """What the note under the button says about the values that are in force now, and which
        of the two buttons that is worth for: the way back only has a door while the search is
        what the crossover is built from."""
        self.tune_note.setText(self._tune_words(self._custom_parts) if self._custom_parts else "")
        self.b_untune.setEnabled(bool(self._custom_parts))

    def _reset_tune(self):
        """The hand asks for the values of the books back: forget the answer of the search.

        What is dropped is the answer and nothing else - the fields of the crossover keep what
        they say - so the parts, the drawing of the schematic and the list of the shop go back to
        the ladder of the tables with the next recomputation. The answer is not remembered in the
        settings either, so a dialog that is opened again starts from the books too.
        """
        if not self._custom_parts:
            return                      # nothing to take back; the button is greyed out anyway
        self._custom_parts, self._tuned_at = {}, None
        self.b_untune.setEnabled(False)
        self.tune_note.setText(tr("the values of the books are in the crossover again"))
        self._changed()

    def _ask_tune(self):
        """Flatter values for this crossover are worth a second of searching: look in the
        background.

        The search works on the design of the fields and never on the screen, so an answer is only
        trusted when the fields still say what they said when it started; a hand that kept moving
        drops it and the note says what is in force now. An answer that is not worth a bag of new
        resistors is said so plainly, because a search always finds something: then the values of
        the books stay, and the one thing the dialog must never do is sell a tenth of a decibel as
        an improvement.
        """
        if self._tune_job is not None and not self._tune_job.done:
            return                      # one search at a time; the button waits
        if not is_top(self.box.currentData()):
            return                      # the search plays two branches; one driver has none
        design = self._design if isinstance(self._design, st.Design) else None
        if design is None:
            return
        design = design.with_(custom_parts=None)      # from the books, never from an answer
        key = self._crossover_key()
        self.b_tune.setEnabled(False)
        self.b_untune.setEnabled(False)       # one search at a time, and no way back mid-way
        self.tune_note.setText(tr("looking for flatter values…"))

        def work(_report):
            return speaker_optimize.tune(design)

        def done(got):
            self._tune_job = None
            if not background.alive(self):
                return
            self.b_tune.setEnabled(True)
            self.b_untune.setEnabled(bool(self._custom_parts))
            if self._crossover_key() != key:
                self._show_tune_note()           # the hand already went on to another design
                return
            if not speaker_optimize.helps(got):
                self._custom_parts, self._tuned_at = {}, None
                self.tune_note.setText(tr("the values of the books are already as flat as these "
                                          "parts can make this crossover: {book} dB at its worst "
                                          "and {book_rms} dB on average").format(
                                              book=round(got["max"]["book"], 1),
                                              book_rms=round(got["rms"]["book"], 1)))
                return
            self._custom_parts = got
            self._tuned_at = key
            self._show_tune_note()
            self._changed()

        def failed(exc):
            self._tune_job = None
            if background.alive(self):
                self.b_tune.setEnabled(True)
                self.b_untune.setEnabled(bool(self._custom_parts))
                self.tune_note.setText(str(exc))

        self._tune_job = background.run(
            None, work, text=tr("Searching the crossover…"), can_cancel=False,
            show_dialog=False, on_done=done, on_error=failed)

    def _show_parts(self):
        """One line per component of the crossover, with what to order and what it burns."""
        self.parts.setRowCount(0)
        for row in self._parts:
            r = self.parts.rowCount()
            self.parts.insertRow(r)
            for col, text in enumerate((row["branch"], row["pos"], row["what"], row["ideal"],
                                        row["value"], part_detail(row), part_rating(row))):
                self.parts.setItem(r, col, QTableWidgetItem(str(text)))
        self.b_copy_parts.setEnabled(bool(self._parts))
        self.parts_note.setText("" if self._parts else tr("there is nothing to copy yet"))

    def _show_section(self, design):
        """The horn cut open, or nothing at all when the box is not a horn."""
        if isinstance(design, sh.Design):
            try:
                self.section.set_section(sh.horn_section(design))
            except Exception:                       # a horn that grew while we looked
                self.section.set_section(None, tr("The horn could not be drawn."))
        else:
            self.section.set_section(None)

    def _show_diagram(self, design):
        """The wiring ladder of the crossover and the parts to buy for it, or nothing at all.

        A top of two ways is the only cabinet here with a ladder of its own, and its shop list
        comes from the same netlist as the diagram: the two always tell the same story. An LR2
        plays its horn driver in reverse, which is the one thing the drawing cannot say with a
        wire and the user has to know while soldering.
        """
        self._shop = []
        self.diagram_warning.setText("")
        self.diagram_warning.setVisible(False)
        if design is None:
            self.diagram.set_drawing(None)
        else:
            try:
                self._shop = speaker_schematic.bom(design)
                self.diagram.set_drawing(speaker_schematic.schematic(design))
            except Exception:                       # a top that grew while we looked
                self._shop = []
                self.diagram.set_drawing(None, tr("The crossover could not be drawn."))
        if self._shop and str(getattr(design, "order", "")) == "LR2":
            self.diagram_warning.setText(
                f'<span style="color:{theme.color("warn")}">'
                f'{tr("Wire the horn driver in reverse (+ to the return)")}</span>')
            self.diagram_warning.setVisible(True)
        self.shop.setRowCount(0)
        for row in self._shop:
            r = self.shop.rowCount()
            self.shop.insertRow(r)
            for col, text in enumerate(shop_cells(row)):
                self.shop.setItem(r, col, QTableWidgetItem(str(text)))
        self.b_diagram.setEnabled(bool(self._shop))
        self.b_copy_shop.setEnabled(bool(self._shop))
        self.shop_note.setText("" if self._shop else tr("there is nothing to copy yet"))

    def _fail(self, message: str):
        """What the fields ask is no cabinet: say it under the graph and draw nothing."""
        self._design = None
        self._curves = None
        self._box_pair = None
        self._parts = []
        self._warnings = [message]
        self._cuts = []
        self._error = message
        self._compare = [(line, message) for line in COMPARE_ROWS]
        self._show_summary([])
        self._show_modes(None)
        self._show_arrangement()
        self._show_costs()
        self._show_build()
        self._show_cuts([])
        self._show_compare()
        self._show_parts()
        self._show_advice([])
        self._show_warnings([message])
        self._show_section(None)
        self._show_diagram(None)
        self._show_top(None)
        self._enable_buttons(False)
        self._draw()

    def _enable_buttons(self, on: bool):
        """There is only something to build when there is a cabinet."""
        self.b_sheet.setEnabled(on)
        self.b_model.setEnabled(on)

    def _show_summary(self, rows):
        """The numbers of the cabinet, exactly as speaker_box.summary words them."""
        self.summary.setRowCount(0)
        for name, value in rows:
            r = self.summary.rowCount()
            self.summary.insertRow(r)
            self.summary.setItem(r, 0, QTableWidgetItem(str(name)))
            self.summary.setItem(r, 1, QTableWidgetItem(str(value)))

    def _show_modes(self, design):
        """One line per standing wave of the air inside the box, with the cone and the way out on
        it.

        A note that neither the cone drives nor any way out lets go is muted, so the notes the box
        really rings with stand out; what to do about those is the line under the table.  A sealed
        box has no mouth, but its cone is a way out all the same, so its notes are heard too.  A
        horn and a horn-loaded top have no box of their own to ring in and get no page at all.

        The map under the table draws the note that is selected: the two cuts of the box of this
        cabinet, so that where a node falls under a cone or under a mouth can be seen and not only
        read in the two columns.  The note that comes out the most is the one it starts with.
        """
        self.modes.setRowCount(0)
        self.modes_note.setText("")
        self._mode_cab = None
        self.mode_map.set_mode(None, message=tr("No standing waves to draw."))
        if not isinstance(design, (sb.Design, st.Design)):
            return
        try:
            found = sm.heard_modes(design)
            advice = sm.damping_advice(design, found)
            cab = st.cabinet(design) if isinstance(design, st.Design) else sb.cabinet(design)
        except Exception as e:                    # a box that changed under our hands
            self.modes_note.setText(tr("The standing waves could not be worked out: {error}")
                                    .format(error=e))
            return
        for mode in found:
            r = self.modes.rowCount()
            self.modes.insertRow(r)
            heard = float(mode["heard"])
            for col, text in enumerate((round(mode["f"]), sm.trio(mode), sm.kind_name(mode),
                                        mode["axis"], f"{mode['driver']:.2f}",
                                        f"{mode['port']:.2f}", f"{mode['out']:.2f}",
                                        f"{heard:.2f}",
                                        tr("yes") if mode["in_band"] else tr("no"))):
                item = QTableWidgetItem(str(text))
                if heard < sm.HEARD_MODE:
                    item.setForeground(QColor(theme.color("muted")))
                if col == 0:
                    item.setData(Qt.UserRole, mode)   # the note the map of this row draws
                self.modes.setItem(r, col, item)
        self.modes_note.setText(" ".join(advice))
        self._mode_cab = cab
        if found:
            # the note that comes out the most is the one worth looking at first
            self.modes.selectRow(max(range(len(found)), key=lambda r: float(found[r]["heard"])))

    def _show_mode_map(self, *_args):
        """The pressure map of the note that is selected in the table: the two cuts of the box of
        this very cabinet, with the cone and the mouths on them."""
        row = self.modes.currentRow()
        if row < 0:
            chosen = self.modes.selectedItems()
            row = chosen[0].row() if chosen else -1
        item = self.modes.item(row, 0) if row >= 0 else None
        mode = item.data(Qt.UserRole) if item is not None else None
        cab = self._mode_cab
        if not isinstance(mode, dict) or not isinstance(cab, dict):
            self.mode_map.set_mode(None, message=tr("No standing waves to draw."))
            return
        inner = cab["inner"]
        self.mode_map.set_mode(mode, inner, _mode_cones(cab), sm.mouth_points(cab),
                               sm.velocity_peaks(mode, inner))

    def _show_arrangement(self):
        """The Arrangement page: the boxes of the stack, the curve of the front to the back over
        the band, the pattern in the horizontal plane at three frequencies and the table of what
        the DSP has to do with every box.

        The stack stands in the air of this cabinet and not in the curves of it: the places and
        the delays come from the fields, and the spacing of the rule from the depth of the cabinet
        and the speed of sound in it.  When the fields ask for no cabinet there is no depth to take
        and the page is cleared, like the rest of them.
        """
        if self._design is None:
            self.arr_graph.set_curve(None, "f2b", tr("dB"))
            self.arr_polar.set_pattern((), ())
            self.arr_settings.setRowCount(0)
            self.b_arr_copy.setEnabled(False)
            self.arr_note.setText("")
            return
        boxes, c = self._arrangement_boxes()
        freqs = np.geomspace(sarr.BAND_LO, sarr.BAND_HI, 181)
        angles = np.arange(-180.0, 180.1, 2.0)
        try:
            f2b = sarr.front_to_back(boxes, freqs, c)
            pattern = [(f"{f:g}", colour, sarr.polar(boxes, f, angles, c))
                       for f, colour in zip(sarr.POLAR_FREQS, ARRANGE_COLOURS)]
            words = sarr.summary(boxes, float(self.arr_target.value()), c)
        except Exception as e:                    # a field that moved under our hands
            self.arr_graph.set_curve(None, "f2b", tr("dB"), 0.0, str(e))
            self.arr_polar.set_pattern(angles, (), str(e))
            self.arr_settings.setRowCount(0)
            self.b_arr_copy.setEnabled(False)
            self.arr_note.setText(tr("The arrangement could not be worked out: {error}")
                                  .format(error=e))
            return
        self.arr_graph.set_curve({"freqs": freqs, "f2b": f2b}, "f2b", tr("dB"))
        self.arr_polar.set_pattern(angles, pattern)
        rows = sarr.settings(boxes)
        self.arr_settings.setRowCount(0)
        for row in rows:
            r = self.arr_settings.rowCount()
            self.arr_settings.insertRow(r)
            for col, text in enumerate(sarr.settings_cells(row)):
                self.arr_settings.setItem(r, col, QTableWidgetItem(str(text)))
        self.b_arr_copy.setEnabled(bool(rows))
        self.arr_note.setText(words)

    def _show_cuts(self, rows):
        """One line per panel, with what is sawn out of it in the note."""
        self.cuts.setRowCount(0)
        for row in rows:
            r = self.cuts.rowCount()
            self.cuts.insertRow(r)
            for col, key in enumerate(("name", "width", "height", "thickness", "qty", "note")):
                self.cuts.setItem(r, col, QTableWidgetItem(str(row[key])))
        self.b_copy.setEnabled(bool(rows))
        self.copy_note.setText("" if rows else tr("there is nothing to copy yet"))

    def _show_compare(self):
        """The numbers beside each other: this cabinet first, then every design that is drawn.

        A column is a whole design or nothing, so a design that cannot be computed carries its
        reason in every cell, muted where a number should stand. The first column says what the
        row is about, the colour of a header is the colour of that design on every graph.
        """
        designs = [(tr("This cabinet"), self._compare, None)]
        for i, (ref, rows) in enumerate(zip(self._refs, self._ref_compare)):
            if ref.visible:
                designs.append((ref.name, rows, reference_color(i)))
        self.compare.clear()
        self.compare.setColumnCount(len(designs) + 1)
        self.compare.setRowCount(len(COMPARE_ROWS))
        self.compare.setHorizontalHeaderItem(0, QTableWidgetItem(tr("Item")))
        for r, line in enumerate(COMPARE_ROWS):
            self.compare.setItem(r, 0, QTableWidgetItem(str(line)))
        for col, (name, rows, colour) in enumerate(designs, start=1):
            head = QTableWidgetItem(name)
            if colour is None:
                head.setToolTip(tr("The cabinet of the fields on the screen"))
            else:
                head.setIcon(swatch(colour, 12))
                head.setToolTip(tr("The kept design {name}").format(name=name))
            self.compare.setHorizontalHeaderItem(col, head)
            broken = len(rows) > 1 and all(str(value) == str(rows[0][1]) for _n, value in rows)
            for r in range(len(COMPARE_ROWS)):
                value = rows[r][1] if r < len(rows) else NO_NUMBER
                item = QTableWidgetItem(str(value))
                item.setToolTip(str(value))
                if broken:
                    item.setForeground(QColor(theme.color("muted")))
                self.compare.setItem(r, col, item)

    def _show_warnings(self, warns):
        """What is wrong with this cabinet, one sentence per line."""
        self.warn_note.setText("<br>".join(
            f'<span style="color:{theme.color("warn")}">{w}</span>' for w in warns))

    def _show_advice(self, advice):
        """The ports that do fit, but only while the chosen one does not."""
        while self.advice_buttons.count():
            item = self.advice_buttons.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        if not advice:
            self.advice.setVisible(False)
            return
        self.advice_text.setText(tr("The port of this box does not fit. What does fit:"))
        for option in advice:
            button = QPushButton(_option_label(option))
            button.setToolTip(option["text"])
            button.clicked.connect(lambda checked=False, o=option: self._take_option(o))
            self.advice_buttons.addWidget(button)
        self.advice_buttons.addStretch(1)
        self.advice.setVisible(True)

    def _take_option(self, option):
        """One of the proposed ports: fill it in and let everything follow."""
        self._sync = True
        try:
            self._set_data(self.port_kind, option["kind"])
            self.port_count.setValue(int(option["count"]))
            self.port_area.setValue(float(option["area"]))
            if option.get("tune"):
                self._set_data(self.alignment, "manual")
                self.fb.setValue(float(option["fb"]))
            self._port_kind_changed()
        finally:
            self._sync = False
        self._touched_port = True
        self._recompute()

    def _draw(self, *_args):
        """The chosen curve, with the limit line and the words that say what they mean."""
        key = self._graph_key()
        box = str(self.box.currentData())
        if is_top(box) or is_horn_top(box):
            self._draw_top(key)
            return
        self._show_graph(False, key)
        unit = self._graph_unit(key)
        horn = is_horn(box)
        sealed = box == "sealed"
        driver = self._chosen_driver()
        limit, words, limits = 0.0, "", ()
        if key == "excursion_mm":
            limit = driver.xmax if driver is not None else 0.0
            words = tr("The dashed line is the maximum excursion Xmax of the driver.")
            if _radiator_travels(self._curves):
                # the diaphragm of the radiator comes with the cone on the one millimetre axis,
                # in the brown of the line that says where it bottoms
                xmax = float(getattr(self._design, "pr_xmax", 0.0) or 0.0)
                words = (tr("The dashed lines are the maximum excursion Xmax of the driver and "
                            "of the radiator; the brown diaphragm travels where the cone of the "
                            "driver stands still.") if xmax > 0 else
                         tr("The brown curve is the travel of the radiator; fill in its Xmax to "
                            "see where the diaphragm bottoms."))
                if xmax > 0:
                    limits = ((xmax, "#8d6e63", tr("Radiator {v} mm").format(v=f"{xmax:g}")),)
        elif key == "port_ms":
            if horn:
                limit = sh.MOUTH_VMAX
                words = tr("The dashed line is {v} m/s; above it the air of the horn starts to "
                           "make noise.").format(v=f"{sh.MOUTH_VMAX:g}")
            else:
                # a printed tube that flares at both ends carries a little more before it
                # chuffs (`speaker_box.port_vmax`)
                flared = (str(self.port_kind.currentData()) == "round"
                          and self.printed_port.isChecked())
                limit = sb.PORT_VMAX_FLARED if flared else sb.PORT_VMAX
                words = tr("The dashed line is {v} m/s; above it the air of the port starts to "
                           "chuff.").format(v=f"{limit:g}")
        elif key == "max_spl":
            words = self._max_spl_words()
        elif key == "spl":
            # a bandpass has no crossover, so no gray line stands beside its curve either
            words = ("" if is_bandpass(box) else
                     tr("The gray line is the cabinet without the filters of the crossover."))
            if self._curves is not None and getattr(self._design, "dsp", ()):
                words += " " + tr("The thin line is that chain as the biquads of a DSP play it, "
                                  "at {rate}.").format(
                    rate=f"{self.dsp_page.sample_rate():g} Hz")
            if self._box_frd is not None:
                words = (words + " " + self._box_response_words()).strip()
        elif key == "baffle_db":
            words = self._baffle_words()
        elif key == "force_n" and self._curves is not None:
            words = tr("The force with which the cone pushes on the baffle; the peak of this "
                       "line is what the bracing is worked out from.")
            accel = np.asarray(self._curves.get("accel_ms2", ()), dtype=float)
            if accel.size:
                a = float(np.max(accel))
                words += " " + tr("The cone accelerates at most {a} m/s² ({g} g).").format(
                    a=round(a), g=round(a / 9.81, 1))
        elif key == "current_a" and self._curves is not None:
            words = tr("The amplifier swings the voltage the filters in front of it leave, so "
                       "inside the band the red current and the watts peak where the impedance "
                       "dips. With its phase the load heats the amplifier at worst like a "
                       "resistor of {v} ohm: the EPDR of the cabinet.").format(
                v=f"{sb.epdr(self._curves['impedance']):.1f}")
        elif key == "impedance" and self._box_zma is not None:
            words = self._box_tuning_words()
        message = ""
        if self._curves is None:
            message = self._error or tr("Nothing to draw yet.")
        elif key == "port_ms" and not horn and (sealed or not bool(np.any(
                np.abs(np.asarray(self._curves["port_ms"], dtype=float)) > 1e-9))):
            message = tr("This cabinet has no port.")
        curves = self._curves
        if key == "impedance" and curves is not None and self._box_zma is not None:
            measured = self._measured_impedance()
            if measured is not None:
                curves = dict(curves, measured_impedance=measured)
        if key == "spl" and curves is not None and self._box_frd is not None:
            measured = self._measured_response()
            if measured is not None:
                curves = dict(curves, measured_spl=measured)
                spl = np.asarray(curves["spl"], dtype=float)
                filt = np.asarray(curves.get("filter_db", np.zeros(spl.shape)), dtype=float)
                if filt.shape == spl.shape and np.nanmax(np.abs(filt)) >= 0.05:
                    curves["cabinet_spl"] = spl - filt
        self._set_graph_note(words)
        self.graph.set_curve(None if message and self._curves is not None else curves,
                             key, unit, limit, message, self._reference_series(),
                             limits=limits, digital=self._digital_curve(key))

    def _draw_top(self, key: str = "spl"):
        """The chosen curve of the top.

        The response comes on the graph that draws both branches and their sum, because that
        is where the crossover can be seen; every other curve of the top is a single line and
        so comes on `TopCurveGraph`, over the same wide band.
        """
        self._show_graph(True, key)
        if key != "spl":
            message = "" if self._curves is not None else (self._error
                                                           or tr("Nothing to draw yet."))
            words = ""
            if key == "max_spl":
                words = self._max_spl_words()
            elif key == "baffle_db":
                words = self._baffle_words()
            self._set_graph_note(words)
            self.top_curve.set_curve(self._curves, key, self._graph_unit(key), 0.0, message,
                                     self._reference_series())
            return
        if self._curves is None:
            self._set_graph_note("")
            self.top_graph.set_curves(None, self._error or tr("Nothing to draw yet."))
            return
        self._set_graph_note(
            tr("The dashed line is the crossover; the gray line is the top with the components "
               "of the drawing instead of the ones of the shop."))
        self.top_graph.set_curves(self._curves, "", self._reference_series())

    # ------------------------------------------------------------------ the result
    def _copy_cuts(self):
        """Copy: the cut list on the clipboard, a tab between the columns."""
        try:
            text = cut_list_text(self.options())
        except ValueError as e:
            self._hint(str(e))
            return
        QApplication.clipboard().setText(text)
        self.copy_note.setText(tr("the cut list is on the clipboard"))
        self._hint(tr("The cut list of the cabinet is on the clipboard."))

    def _copy_parts(self):
        """Copy parts list: the crossover on the clipboard, a tab between the columns."""
        if not self._parts:
            return
        QApplication.clipboard().setText(parts_text(self._parts))
        self.parts_note.setText(tr("the parts list is on the clipboard"))
        self._hint(tr("The parts of the crossover are on the clipboard."))

    def _copy_shop(self):
        """Copy shop list: what to buy for the crossover, a tab between the columns."""
        if not self._shop:
            return
        QApplication.clipboard().setText(shop_text(self._shop))
        self.shop_note.setText(tr("the shop list is on the clipboard"))
        self._hint(tr("The shop list of the crossover is on the clipboard."))

    def _place_diagram(self):
        """On Worksheet: the wiring diagram of the crossover beside the panels of the cabinet."""
        if self._design is None or not self._shop:
            return
        self.win.place_crossover_diagram(self._design)

    def _hint(self, text: str):
        """Something to read in the status bar, when there is a window with one."""
        hint = getattr(self.win, "hint", None)
        if hint is not None:
            hint.setText(text)

    def _choose(self, mode):
        self.mode = mode
        self.accept()

    def _print_hardware(self):
        """"Print hardware...": the corner protectors, the feet and the handle cups of this
        cabinet, on the bed.

        The values stay with the choices of this dialog, under the settings that start with
        ``speaker_``; OK puts the parts in the window, when there is a window to put them in.
        """
        settings = getattr(self.win, "settings", None)
        bed = getattr(settings, "bed_size", None)
        dlg = CabinetHardwareDialog(self, self.design(),
                                    bed=None if bed is None
                                    else tuple(float(v) for v in bed[:2]))
        if dlg.exec() != QDialog.Accepted:
            return
        o = dlg.values()
        q = qsettings()
        for key, value in o.items():
            q.setValue(SETTING + "hw_" + key, value)
        q.sync()
        make = getattr(self.win, "make_cabinet_hardware", None)
        if make is not None:
            make(dict(o, name=self.windowTitle(), **dlg.grille_size()))

    # ------------------------------------------------------------------ closing
    def done(self, result):
        self._leave()
        super().done(result)

    def closeEvent(self, event):
        self._leave()
        super().closeEvent(event)

    def _leave(self):
        """Once, by any road: the timers stop and the choices stay."""
        if self._closed:
            return
        self._closed = True
        self._timer.stop()
        self._pieces_timer.stop()
        self.remember()
