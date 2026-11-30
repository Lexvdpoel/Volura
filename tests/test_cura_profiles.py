"""Printer profiles for slicing: Cura's definitions, nozzles, materials and qualities.

`cura_profiles.Library` reads a Cura `resources` folder and `Printer.stacks` turns one choice of
nozzle, material and quality into the worked-out settings CuraEngine slices with. These tests
build a small library of their own, so every rule can be seen at work: a formula is worked out
from the extruder that asks for it, the topmost layer wins (your own value, the quality, the
material, the nozzle, the definition), a setting that is not per extruder comes from the global
stack, `resolve` and `limit_to_extruder` behave as in Cura, a formula that fails counts as 0, and
the materials and qualities a printer offers are the ones Cura would offer.

At the end, when the Cura library is there (tools/fetch_curaengine.py), the same is checked
against the real profiles.

Run with:  python -m pytest tests/test_cura_profiles.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest  # noqa: E402

from volura import cura_profiles, slicer  # noqa: E402

FDMPRINTER = {
    "name": "FFF Printer", "version": 2,
    "metadata": {"visible": False, "has_materials": True, "preferred_material": "generic_pla"},
    "settings": {
        "machine_settings": {"type": "category", "children": {
            "machine_width": {"type": "float", "default_value": 100,
                              "settable_per_extruder": False},
            "machine_extruder_count": {"type": "int", "default_value": 1,
                                       "settable_per_extruder": False},
            "machine_nozzle_size": {"type": "float", "default_value": 0.4},
            "material_diameter": {"type": "float", "default_value": 2.85},
            "machine_start_gcode": {"type": "str", "default_value": "G28",
                                    "settable_per_extruder": False}}},
        "resolution": {"type": "category", "children": {
            "layer_height": {"type": "float", "default_value": 0.1,
                             "settable_per_extruder": False},
            "line_width": {"type": "float", "default_value": 0.4, "value": "machine_nozzle_size"},
            "wall_thickness": {"type": "float", "default_value": 0.8,
                               "value": "line_width * 2"},
            "broken": {"type": "float", "default_value": 5, "value": "no_such_setting * 2"}}},
        "material": {"type": "category", "children": {
            "default_material_print_temperature": {"type": "float", "default_value": 210},
            "material_print_temperature": {"type": "float", "default_value": 210,
                                           "value": "default_material_print_temperature"},
            "default_material_bed_temperature": {"type": "float", "default_value": 60,
                                                 "settable_per_extruder": False},
            "material_bed_temperature": {"type": "float", "default_value": 60,
                                         "value": "default_material_bed_temperature",
                                         "settable_per_extruder": False}}},
        "speed": {"type": "category", "children": {
            "speed_print": {"type": "float", "default_value": 50},
            "speed_wall": {"type": "float", "default_value": 25, "value": "speed_print / 2"},
            "speed_travel": {"type": "float", "default_value": 150}}},
        "support": {"type": "category", "children": {
            "support_extruder_nr": {"type": "extruder", "default_value": "0",
                                    "settable_per_extruder": False},
            "support_line_width": {"type": "float", "default_value": 0.4,
                                   "value": "line_width",
                                   "limit_to_extruder": "support_extruder_nr"}}},
        "adhesion": {"type": "category", "children": {
            "adhesion_type": {"type": "enum", "default_value": "brim",
                              "resolve": "min(extruderValues('adhesion_type'), "
                                         "key=('raft', 'brim', 'skirt', 'none').index)",
                              "settable_per_extruder": False}}},
    },
}
FDMEXTRUDER = {"name": "Extruder", "version": 2, "metadata": {"visible": False},
               "settings": {"machine_settings": {"type": "category", "children": {
                   "extruder_nr": {"type": "extruder", "default_value": "0"}}}}}
PRINTER = {"name": "Test Printer", "version": 2, "inherits": "fdmprinter",
           "metadata": {"visible": True, "manufacturer": "Volura", "has_variants": True,
                        "has_machine_quality": True, "preferred_variant_name": "0.4mm Nozzle",
                        "preferred_quality_type": "standard",
                        "machine_extruder_trains": {"0": "testprinter_extruder_0"}},
           "overrides": {"machine_width": {"default_value": 220},
                         "material_diameter": {"default_value": 1.75}}}
EXTRUDER = {"name": "Extruder 1", "version": 2, "inherits": "fdmextruder",
            "metadata": {"machine": "testprinter", "position": "0"},
            "overrides": {"extruder_nr": {"default_value": 0}}}
DUAL = {"name": "Dual Printer", "version": 2, "inherits": "fdmprinter",
        "metadata": {"visible": True, "manufacturer": "Volura",
                     "machine_extruder_trains": {"0": "dual_extruder_0",
                                                 "1": "dual_extruder_1"}},
        "overrides": {"machine_extruder_count": {"default_value": 2},
                      "support_extruder_nr": {"default_value": "1"},
                      "material_diameter": {"default_value": 1.75}}}


def _inst(path, general, metadata, values):
    lines = ["[general]"] + [f"{k} = {v}" for k, v in general.items()] + ["", "[metadata]"]
    lines += [f"{k} = {v}" for k, v in metadata.items()] + ["", "[values]"]
    lines += [f"{k} = {v}" for k, v in values.items()]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _material(path, base, kind, diameter, temperature, machine_temperature=None):
    machine = ""
    if machine_temperature is not None:
        machine = (f'<machine><machine_identifier manufacturer="Volura" product="testprinter"/>'
                   f'<setting key="print temperature">{machine_temperature}</setting></machine>')
    path.write_text(f"""<?xml version="1.0" encoding="UTF-8"?>
<fdmmaterial xmlns="http://www.ultimaker.com/material" version="1.3">
  <metadata><name><brand>Generic</brand><material>{kind}</material><color>Generic</color></name>
    <GUID>{base}-guid</GUID><version>1</version><color_code>#ffffff</color_code></metadata>
  <properties><density>1.24</density><diameter>{diameter}</diameter></properties>
  <settings><setting key="print temperature">{temperature}</setting>
    <setting key="heated bed temperature">55</setting>{machine}</settings>
</fdmmaterial>
""", encoding="utf-8")


@pytest.fixture
def library(tmp_path):
    d = tmp_path / "definitions"
    e = tmp_path / "extruders"
    d.mkdir()
    e.mkdir()
    for name, doc in (("fdmprinter", FDMPRINTER), ("fdmextruder", FDMEXTRUDER),
                      ("testprinter", PRINTER), ("dual", DUAL)):
        (d / f"{name}.def.json").write_text(json.dumps(doc), encoding="utf-8")
    (e / "testprinter_extruder_0.def.json").write_text(json.dumps(EXTRUDER), encoding="utf-8")
    for i in (0, 1):
        doc = dict(EXTRUDER, metadata={"machine": "dual", "position": str(i)},
                   overrides={"extruder_nr": {"default_value": i}})
        (e / f"dual_extruder_{i}.def.json").write_text(json.dumps(doc), encoding="utf-8")
    for size in ("0.4", "0.6"):
        _inst(tmp_path / "variants" / "test" / f"testprinter_{size}.inst.cfg",
              {"definition": "testprinter", "name": f"{size}mm Nozzle", "version": 4},
              {"hardware_type": "nozzle", "type": "variant"}, {"machine_nozzle_size": size})
    q = tmp_path / "quality"
    _inst(q / "test" / "global_standard.inst.cfg",
          {"definition": "testprinter", "name": "Standard Quality", "version": 4},
          {"global_quality": "True", "quality_type": "standard", "type": "quality"},
          {"layer_height": "0.2", "wall_thickness": "=line_width * 3"})
    _inst(q / "test" / "global_draft.inst.cfg",
          {"definition": "testprinter", "name": "Draft Quality", "version": 4},
          {"global_quality": "True", "quality_type": "draft", "type": "quality"},
          {"layer_height": "0.3"})
    _inst(q / "test" / "global_fine.inst.cfg",
          {"definition": "testprinter", "name": "Fine Quality", "version": 4},
          {"global_quality": "True", "quality_type": "fine", "type": "quality"},
          {"layer_height": "0.1"})
    for qt in ("standard", "draft"):
        _inst(q / "test" / f"pla_{qt}_0.4.inst.cfg",
              {"definition": "testprinter", "name": qt, "version": 4},
              {"quality_type": qt, "material": "generic_pla_175", "variant": "0.4mm Nozzle",
               "type": "quality"}, {"speed_print": "40"})
    _inst(q / "draft.inst.cfg", {"definition": "fdmprinter", "name": "Draft", "version": 4},
          {"global_quality": "True", "quality_type": "draft", "type": "quality"},
          {"layer_height": "0.25"})
    m = tmp_path / "materials"
    m.mkdir()
    _material(m / "generic_pla_175.xml.fdm_material", "generic_pla_175", "PLA", 1.75, 200, 215)
    _material(m / "generic_petg_175.xml.fdm_material", "generic_petg_175", "PETG", 1.75, 240)
    _material(m / "generic_pla.xml.fdm_material", "generic_pla", "PLA", 2.85, 200)
    return cura_profiles.Library(str(tmp_path))


def _choose(lib, did="testprinter", nozzle="0.4mm Nozzle", material="generic_pla_175",
            quality="standard", user=None):
    p = lib.printer(did)
    v = next((x for x in p.variants if x.name == nozzle), None)
    mat = next((x for x in p.materials(v) if x.id == material), None)
    return p.stacks(v, mat, quality, user)


# ------------------------------------------------------------------ the library

def test_only_printers_you_can_choose_are_listed(library):
    ids = [m[0] for m in library.machines]
    assert ids == ["dual", "testprinter"], "base definitions are not printers"
    assert ("testprinter", "Test Printer", "Volura") in library.machines


def test_a_printer_offers_its_own_nozzles_and_prefers_the_one_it_names(library):
    p = library.printer("testprinter")
    assert [v.name for v in p.variants] == ["0.4mm Nozzle", "0.6mm Nozzle"]
    assert p.default_variant().name == "0.4mm Nozzle"


def test_a_printer_offers_the_materials_of_its_filament_only(library):
    p = library.printer("testprinter")
    ids = [m.id for m in p.materials(p.default_variant())]
    assert set(ids) == {"generic_pla_175", "generic_petg_175"}, "a 2.85 mm material for 1.75"
    assert p.default_material().id == "generic_pla_175"


def test_a_quality_is_offered_only_where_the_material_has_a_profile_for_it(library):
    p = library.printer("testprinter")
    v = p.default_variant()
    pla = next(m for m in p.materials(v) if m.id == "generic_pla_175")
    types = [q[0] for q in p.qualities(v, pla)]
    assert types == ["standard", "draft"], "sorted by layer height, without 'fine'"
    assert p.qualities(v, pla)[0] == ("standard", "Standard Quality", 0.2)
    assert p.default_quality(v, pla) == "standard"


def test_a_material_without_profiles_borrows_those_of_its_kind(library):
    """PETG has no quality profiles here; Cura then falls back to the global qualities."""
    p = library.printer("testprinter")
    v = p.default_variant()
    petg = next(m for m in p.materials(v) if m.id == "generic_petg_175")
    assert {q[0] for q in p.qualities(v, petg)} >= {"standard", "draft"}


def test_a_printer_without_own_qualities_uses_the_general_ones(library):
    p = library.printer("dual")
    assert [q[0] for q in p.qualities()] == ["draft"]
    st = p.stacks(None, p.default_material(), "draft")
    assert st.glob.get("layer_height") == pytest.approx(0.25)


# ------------------------------------------------------------------ the stacks

def test_the_quality_sets_the_layer_height(library):
    assert _choose(library).glob.get("layer_height") == pytest.approx(0.2)
    assert _choose(library, quality="draft").glob.get("layer_height") == pytest.approx(0.3)


def test_a_formula_is_worked_out_from_the_extruder_that_asks(library):
    """The quality says wall_thickness = line_width * 3, and line_width is the nozzle size."""
    st = _choose(library, nozzle="0.6mm Nozzle")
    e = st.extruders[0]
    assert e.get("line_width") == pytest.approx(0.6)
    assert e.get("wall_thickness") == pytest.approx(1.8)


def test_the_extruder_quality_and_formulas_on_top_of_it(library):
    e = _choose(library).extruders[0]
    assert e.get("speed_print") == pytest.approx(40.0), "the extruder quality sets the speed"
    assert e.get("speed_wall") == pytest.approx(20.0), "speed_wall follows the speed"


def test_the_material_sets_its_temperatures_and_the_printer_its_own(library):
    st = _choose(library)
    e = st.extruders[0]
    assert e.get("default_material_print_temperature") == pytest.approx(215), \
        "the material file has its own temperature for this printer"
    assert e.get("material_print_temperature") == pytest.approx(215)
    assert st.glob.get("material_bed_temperature") == pytest.approx(60), \
        "not per extruder: from the global stack, which has no material"


def test_your_own_values_win(library):
    st = _choose(library, user={"layer_height": 0.12, "speed_print": 70.0})
    assert st.glob.get("layer_height") == pytest.approx(0.12)
    assert st.extruders[0].get("speed_wall") == pytest.approx(35.0)


def test_a_setting_not_per_extruder_comes_from_the_global_stack(library):
    st = _choose(library, user={})
    st.extruders[0].layers[0]["machine_width"] = 999       # an extruder may not say it
    assert st.extruders[0].get("machine_width") == pytest.approx(220)


def test_resolve_picks_over_all_extruders(library):
    p = library.printer("dual")
    st = p.stacks(None, None, "draft")
    st.extruders[1].layers[0]["adhesion_type"] = "raft"
    assert st.glob.get("adhesion_type") == "raft", "raft wins over brim in the resolve"
    st = p.stacks(None, None, "draft", {"adhesion_type": "skirt"})
    assert st.glob.get("adhesion_type") == "skirt", "your own value is not resolved"


def test_limit_to_extruder_takes_the_value_of_that_extruder(library):
    p = library.printer("dual")
    st = p.stacks(None, None, "draft")
    st.extruders[1].layers[0]["line_width"] = 0.8
    assert st.extruders[0].get("support_line_width") == pytest.approx(0.8), \
        "support is printed by extruder 1 here"
    assert st.glob.get("support_line_width") == pytest.approx(0.8)


def test_a_formula_that_fails_counts_as_zero(library):
    assert _choose(library).extruders[0].get("broken") == 0


def test_what_curaengine_gets(library):
    st = _choose(library)
    g = st.global_settings()
    e = st.extruder_settings(0)
    assert g["layer_height"] == pytest.approx(0.2) and g["machine_width"] == pytest.approx(220)
    assert {"date", "time", "day", "jobname", "print_bed_temperature"} <= set(g), \
        "the tokens a start g-code may use"
    assert "machine_width" not in e, "an extruder gets only what it may set"
    assert e["material_print_temperature"] == pytest.approx(215)
    assert e["print_temperature"] == pytest.approx(215)
    assert e["material_type"] == "PLA"
    doc = slicer.resolved_settings(st)
    assert set(doc) == {"global", "extruder.0"}
    json.dumps(doc)                                         # all of it is plain JSON


# ------------------------------------------------------------------ more than one filament

def test_a_printer_says_how_many_extruders_it_has(library):
    assert library.printer("testprinter").extruder_count == 1
    assert library.printer("dual").extruder_count == 2


def test_a_filament_changer_feeds_the_one_nozzle_from_more_filaments(library):
    """A Prusa MMU or an ERCF in front of the one nozzle of a printer: CuraEngine has to be
    told there are more filaments, and that all of them share that one nozzle."""
    st = _choose(library)
    cura_profiles.filament_changer(st, 3)
    assert len(st.extruders) == 3
    doc = slicer.resolved_settings(st)
    assert set(doc) == {"global", "extruder.0", "extruder.1", "extruder.2"}
    assert doc["global"]["machine_extruder_count"] == 3
    assert doc["global"]["machine_extruders_share_nozzle"] is True
    for i in range(3):
        e = doc[f"extruder.{i}"]
        assert e["machine_extruders_share_nozzle"] is True
        assert e["machine_extruders_share_heater"] is True
        assert e["machine_nozzle_size"] == doc["extruder.0"]["machine_nozzle_size"]
        assert e["material_print_temperature"] == doc["extruder.0"]["material_print_temperature"]
    json.dumps(doc)


def test_the_slice_dialog_of_this_library_follows_the_colors(library):
    """File > Slice… on these profiles: what the printer can do with the colours is also what
    CuraEngine gets, and every control has a name for a screen reader."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QWidget
    app = QApplication.instance() or QApplication(sys.argv[:1])
    import test_accessibility
    from volura.settings import qsettings
    from volura.slice_dialog import SliceDialog

    class Prefs:
        q = qsettings()
        slice_printer, slice_variant = "testprinter", ""
        slice_material, slice_quality = "", ""
        slice_infill, slice_infill_pattern = 20, "grid"
        slice_support, slice_adhesion = 0, ""
        slice_paint, slice_changes, slice_change_command = 1.0, "5", ""

    class Window(QWidget):
        settings = Prefs()

    colors = [("PLA red", "#d23b3b", 1), ("PLA blue", "#2f6fd6", 2)]
    win = Window()
    dlg = SliceDialog(win, library, colors)
    try:
        dlg.show()
        app.processEvents()
        assert not test_accessibility.report(dlg), test_accessibility.report(dlg)
        assert dlg.extruder_count() == 1 and dlg.table.rowCount() == 2
        assert [box.currentText() for box in dlg._boxes] == ["1", "1"], "one extruder"
        assert [dlg.changes.item(i).text() for i in range(dlg.changes.count())] == ["5 mm"]
        assert dlg.multicolor().changes == [5.0], "the printer changes by hand at 5 mm"
        # the one nozzle with a changer in front of it: three filaments, all sharing it
        dlg.changer.setChecked(True)
        dlg.filaments.setValue(3)
        app.processEvents()
        assert dlg.extruder_count() == 3
        assert [box.currentText() for box in dlg._boxes] == ["1", "2"], "the 3MF order back"
        st = dlg.stacks()
        assert len(st.extruders) == 3
        assert st.glob.get("machine_extruder_count") == 3
        assert st.glob.get("machine_extruders_share_nozzle") is True
        assert st.glob.get("prime_tower_enable") is True
        assert dlg.multicolor().changes == [], "the changer changes the filament itself"
        assert dlg.choice()["changes"] == "5", "the heights stay for a printer without one"
        assert int(dlg.settings.q.value("slice_changer_testprinter")) == 3
        assert not test_accessibility.report(dlg), test_accessibility.report(dlg)
    finally:
        dlg.close()
        win.close()


def test_the_extras_of_the_slice_dialog_follow_the_profile_and_are_remembered(library):
    """File > Slice… > Extras: unticked or 0 puts no key in the settings, the ticks land in
    Cura's names, and a new dialog starts where the previous one left off."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QWidget
    app = QApplication.instance() or QApplication(sys.argv[:1])
    from volura.settings import qsettings
    from volura.slice_dialog import FUZZ_DEFAULT, SliceDialog

    class Prefs:
        q = qsettings()
        slice_printer, slice_variant = "testprinter", ""
        slice_material, slice_quality = "", ""
        slice_infill, slice_infill_pattern = 20, ""
        slice_support, slice_adhesion = 0, ""
        slice_paint, slice_changes, slice_change_command = 1.0, "", ""

    class Window(QWidget):
        settings = Prefs()

    win = Window()
    dlg = SliceDialog(win, library)
    try:
        off = dlg.user_values()
        for key in ("adaptive_layer_height_enabled", "ironing_enabled",
                    "ironing_only_highest_layer", "magic_fuzzy_skin_enabled",
                    "magic_fuzzy_skin_thickness", "wall_line_count"):
            assert key not in off, "unticked leaves it to the profile"
        assert dlg.walls.value() == 0 and dlg.walls.specialValueText() == "Profile"
        assert dlg.fuzz.value() == pytest.approx(FUZZ_DEFAULT)
        assert not dlg.fuzz.isEnabled(), "the thickness follows the Fuzzy skin tick"
        dlg.adaptive.setChecked(True)
        dlg.ironing.setChecked(True)
        dlg.fuzzy.setChecked(True)
        assert dlg.fuzz.isEnabled()
        dlg.fuzz.setValue(0.5)
        dlg.walls.setValue(4)
        on = dlg.user_values()
        assert on["adaptive_layer_height_enabled"] is True
        assert on["ironing_enabled"] is True and on["ironing_only_highest_layer"] is True, \
            "the smooth top of a part, not every flat step"
        assert on["magic_fuzzy_skin_enabled"] is True
        assert on["magic_fuzzy_skin_thickness"] == pytest.approx(0.5)
        assert on["wall_line_count"] == 4
        st = dlg.stacks()
        assert st.glob.get("adaptive_layer_height_enabled") is True
        assert st.glob.get("ironing_only_highest_layer") is True
        assert st.glob.get("magic_fuzzy_skin_thickness") == pytest.approx(0.5)
        assert st.extruders[0].get("magic_fuzzy_skin_enabled") is True
        assert st.glob.get("wall_line_count") == 4
        got = dlg.choice()
        assert got["adaptive"] is True and got["ironing"] is True and got["fuzzy"] is True
        assert got["fuzz"] == pytest.approx(0.5) and got["walls"] == 4
        for key, value in got.items():         # what the window saves to Settings before slicing
            setattr(Prefs, "slice_" + key, value)
        again = SliceDialog(win, library)
        try:
            assert again.adaptive.isChecked() and again.ironing.isChecked()
            assert again.fuzzy.isChecked() and again.fuzz.isEnabled()
            assert again.fuzz.value() == pytest.approx(0.5)
            assert again.walls.value() == 4 and again.user_values()["wall_line_count"] == 4
            again.fuzzy.setChecked(False)
            assert not again.fuzz.isEnabled()
            again.walls.setValue(0)
            off = again.user_values()
            assert "magic_fuzzy_skin_thickness" not in off and "wall_line_count" not in off
            assert again.choice()["walls"] == 0
        finally:
            again.close()
    finally:
        dlg.close()
        win.close()


def test_the_seam_of_the_slice_dialog_is_curas_seam_and_is_remembered(library):
    """File > Slice… > Extras > Seam: <i>Profile</i> says nothing at all, the other four speak
    Cura's own settings, and a new dialog starts where the previous one left off."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QWidget
    QApplication.instance() or QApplication(sys.argv[:1])
    import volura.slice_dialog as slice_dialog
    from volura.settings import qsettings
    from volura.slice_dialog import SliceDialog

    class Prefs:
        q = qsettings()
        slice_printer, slice_variant = "testprinter", ""
        slice_material, slice_quality = "", ""
        slice_infill, slice_infill_pattern = 20, ""
        slice_support, slice_adhesion = 0, ""
        slice_paint, slice_changes, slice_change_command = 1.0, "", ""
        slice_seam = ""                           # nothing was ever chosen on this computer

    class Window(QWidget):
        settings = Prefs()

    win = Window()
    dlg = SliceDialog(win, library)
    try:
        assert dlg.seam.currentText() == "Profile" and dlg.choice()["seam"] == ""
        assert not [k for k in dlg.user_values() if k.startswith("z_seam")], \
            "Profile leaves the seam to the profile"
        for i, (_label, kind, extra) in enumerate(slice_dialog.SEAMS[1:], start=1):
            dlg.seam.setCurrentIndex(i)
            got = {k: v for k, v in dlg.user_values().items() if k.startswith("z_seam")}
            assert got == dict(extra, z_seam_type=kind), kind
            assert dlg.choice()["seam"] == kind
        st = dlg.stacks()
        assert st.glob.get("z_seam_type") == "shortest", "the last choice wins"
        assert st.global_settings().get("z_seam_type") == "shortest", "CuraEngine reads it there"
        for key, value in dlg.choice().items():     # what the window saves before slicing
            setattr(Prefs, "slice_" + key, value)
        again = SliceDialog(win, library)
        try:
            assert again.seam.currentText() == "Shortest" and again.choice()["seam"] == "shortest"
            again.seam.setCurrentIndex([k for _l, k, _e in slice_dialog.SEAMS].index(
                "sharpest_corner"))
            assert again.user_values()["z_seam_corner"] == "z_seam_corner_weighted"
        finally:
            again.close()
    finally:
        dlg.close()
        win.close()


def test_the_style_of_the_support_is_curas_support_structure_and_is_remembered(library):
    """File > Slice… > Style: Normal says nothing at all, because that is what Cura grows anyway,
    Tree asks Cura for its tree structure, the combo only matters when there is support, a vase
    has no support to give a style, and what you picked is what the next dialog starts with -
    also the junk of a settings file that was edited by hand."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QWidget
    app = QApplication.instance() or QApplication(sys.argv[:1])
    import volura.slice_dialog as slice_dialog
    from volura.settings import qsettings
    from volura.slice_dialog import SliceDialog

    class Prefs:
        q = qsettings()
        slice_printer, slice_variant = "testprinter", ""
        slice_material, slice_quality = "", ""
        slice_infill, slice_infill_pattern = 20, ""
        slice_support, slice_adhesion = 0, ""
        slice_support_style = "normal"          # a computer that never picked a style
        slice_paint, slice_changes, slice_change_command = 1.0, "", ""

    class Window(QWidget):
        settings = Prefs()

    win = Window()
    dlg = SliceDialog(win, library)
    try:
        kinds = [kind for _label, kind in slice_dialog.SUPPORT_STYLES]
        normal, tree = kinds
        assert dlg.support_style.currentText() == "Normal"
        assert dlg.choice()["support_style"] == normal
        assert not dlg.support_style.isEnabled(), "no support, so no style to pick"
        assert "support_structure" not in dlg.user_values(), "nothing to support, nothing to say"

        def row(on, kind):
            """The row of the support combo that prints support_enable `on` with support_type
            `kind`; "None" and "Touching the bed" share the kind, so both are needed."""
            return next(i for i, (_label, enable, what) in enumerate(slice_dialog.SUPPORTS)
                        if enable is on and what == kind)

        touching, everywhere = row(True, "buildplate"), row(True, "everywhere")
        assert row(False, "buildplate") == 0, "the first row prints no support at all"
        dlg.support.setCurrentIndex(touching)
        app.processEvents()
        assert dlg.support_style.isEnabled(), "there is support now, so it may have a style"
        assert "support_structure" not in dlg.user_values(), "Normal is what Cura grows anyway"
        dlg.support_style.setCurrentIndex(kinds.index(tree))
        app.processEvents()
        assert dlg.user_values()["support_structure"] == tree
        assert dlg.choice()["support_style"] == tree, "the style belongs to the choice"
        st = dlg.stacks()
        assert st.glob.get("support_structure") == tree, "CuraEngine reads it from the global stack"
        assert st.extruders and all(e.get("support_structure") == tree for e in st.extruders), \
            "every extruder the print uses has it, also the ones a filament changer adds"
        # support that stands everywhere still gets its style from the same combo
        dlg.support.setCurrentIndex(everywhere)
        app.processEvents()
        assert dlg.support_style.isEnabled() and dlg.user_values()["support_structure"] == tree
        # support off again: the style stands aside but keeps what it holds
        Prefs.slice_support, Prefs.slice_support_style = 0, tree
        off = SliceDialog(win, library)
        try:
            assert off.support.currentIndex() == 0 and not off.support_style.isEnabled()
            assert off.support_style.currentText() == "Tree", "the style waits for support again"
            values = off.user_values()
            assert values["support_enable"] is False
            assert "support_structure" not in values, "support that is not printed has no shape"
        finally:
            off.close()
        # a vase prints no support at all, so its style stands aside with the rest
        dlg.support.setCurrentIndex(touching)
        dlg.vase.setChecked(True)
        app.processEvents()
        assert not dlg.support_style.isEnabled(), "a vase has no support to give a style"
        on = dlg.user_values()
        assert on["magic_spiralize"] is True and "support_structure" not in on
        dlg.vase.setChecked(False)
        app.processEvents()
        assert dlg.support_style.isEnabled(), "and it is back where it was"
        assert dlg.user_values()["support_structure"] == tree
        # what the window saves before it slices, and the dialog of the next time
        for key, value in dlg.choice().items():
            setattr(Prefs, "slice_" + key, value)
        again = SliceDialog(win, library)
        try:
            assert again.support_style.currentText() == "Tree"
            assert again.support_style.isEnabled(), "the support that comes back enables it"
            assert again.choice()["support_style"] == tree
            assert again.user_values()["support_structure"] == tree
            # a settings file that says something else is what Cura grows anyway
            for junk in ("sideways", "", None, 4):
                Prefs.slice_support_style = junk
                odd = SliceDialog(win, library)
                try:
                    assert odd.support_style.currentText() == "Normal", repr(junk)
                    assert "support_structure" not in odd.user_values()
                finally:
                    odd.close()
        finally:
            again.close()
    finally:
        dlg.close()
        win.close()


def test_the_style_of_the_support_survives_the_settings_of_the_window():
    """What the window saves before it slices is what the Settings of the next start reads back;
    a settings file that was edited by hand and says something else gets what Cura grows anyway."""
    from volura.app import Settings
    keep = Settings()
    try:
        for want in ("normal", "tree"):
            keep.slice_support_style = want
            keep.save()
            assert Settings().slice_support_style == want
        for junk in ("sideways", "", None, 4):
            keep.q.setValue("slice_support_style", junk)
            keep.q.sync()
            assert Settings().slice_support_style == "normal", repr(junk)
    finally:
        keep.q.remove("slice_support_style")
        keep.q.sync()


def test_vase_mode_prints_one_wall_and_stands_aside_from_the_rest(library):
    """File > Slice… > Extras > Vase mode: Cura's spiralize, the fields a vase does not print
    stand aside without losing what they hold, the info label says what a vase prints, and what
    you ticked is what the next dialog starts with."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QWidget
    app = QApplication.instance() or QApplication(sys.argv[:1])
    import volura.slice_dialog as slice_dialog
    from volura.settings import qsettings
    from volura.slice_dialog import SliceDialog

    class Prefs:
        q = qsettings()
        slice_printer, slice_variant = "testprinter", ""
        slice_material, slice_quality = "", ""
        slice_infill, slice_infill_pattern = 20, ""
        slice_support, slice_adhesion = 0, ""
        slice_paint, slice_changes, slice_change_command = 1.0, "", ""

    class Window(QWidget):
        settings = Prefs()

    win = Window()
    dlg = SliceDialog(win, library)
    try:
        assert not dlg.vase.isChecked() and "magic_spiralize" not in dlg.user_values()
        assert "Vase mode" not in dlg.info.text(), "off has nothing to say"
        dlg.infill.setValue(45)
        dlg.pattern.setCurrentIndex([k for _label, k in slice_dialog.INFILL_PATTERNS].index(
            "honeycomb"))
        dlg.support.setCurrentIndex(2)
        dlg.ironing.setChecked(True)
        dlg.walls.setValue(3)
        dlg.vase.setChecked(True)
        app.processEvents()
        for field in (dlg.infill, dlg.support, dlg.ironing, dlg.walls):
            assert not field.isEnabled(), "a vase prints one wall: the rest has nothing to say"
        assert dlg.infill.value() == 45 and dlg.support.currentIndex() == 2
        assert dlg.ironing.isChecked() and dlg.walls.value() == 3, "the values wait it out"
        on = dlg.user_values()
        assert on["magic_spiralize"] is True
        for key in ("infill_sparse_density", "infill_pattern", "support_enable", "support_type",
                    "ironing_enabled", "ironing_only_highest_layer", "wall_line_count"):
            assert key not in on, f"a vase does not print that: {key}"
        assert dlg.choice()["vase"] is True
        assert "Vase mode prints one wall" in dlg.info.text()
        assert "Build volume" in dlg.info.text(), "the note sits above what the printer can do"
        assert "spiralizes on its own" not in dlg.info.text(), "one part says nothing about it"
        # the one thing vase mode has to say more: how thick the bottom under it is
        assert dlg.vase_bottom.value() == slice_dialog.BOTTOM_MIN, "Profile is the least"
        assert "bottom_layers" not in dlg.user_values(), "Profile leaves the bottom to the profile"
        assert "layers thick" not in dlg.info.text(), "nothing to say about a bottom of Profile"
        dlg.vase_bottom.setValue(6)
        assert dlg.vase_bottom.isEnabled(), "the bottom of a vase is of interest in vase mode"
        assert dlg.user_values()["bottom_layers"] == 6
        assert dlg.user_values()["initial_bottom_layers"] == 6
        assert dlg.choice()["vase_bottom"] == 6
        assert "6 layers thick" in dlg.info.text()
        assert dlg.stacks().glob.get("bottom_layers") == 6
        dlg.vase_bottom.setValue(slice_dialog.BOTTOM_MIN)
        assert "bottom_layers" not in dlg.user_values(), "back to what the profile says"
        assert "layers thick" not in dlg.info.text()
        dlg.vase_bottom.setValue(6)
        assert dlg.stacks().glob.get("magic_spiralize") is True
        dlg.vase.setChecked(False)
        app.processEvents()
        assert not dlg.vase_bottom.isEnabled(), "off, the bottom of a vase says nothing"
        for field in (dlg.infill, dlg.support, dlg.ironing, dlg.walls):
            assert field.isEnabled()
        off = dlg.user_values()
        assert "magic_spiralize" not in off and "Vase mode" not in dlg.info.text()
        assert "bottom_layers" not in off, "a print that is not a vase has no vase bottom"
        assert off["infill_sparse_density"] == pytest.approx(45.0)
        assert off["infill_pattern"] == "honeycomb", "everything is back as it was"
        assert off["wall_line_count"] == 3 and off["ironing_enabled"] is True
        dlg.vase.setChecked(True)
        for key, value in dlg.choice().items():     # what the window saves before slicing
            setattr(Prefs, "slice_" + key, value)
        again = SliceDialog(win, library)
        try:
            assert again.vase.isChecked() and again.user_values()["magic_spiralize"] is True
            assert not again.infill.isEnabled() and not again.walls.isEnabled()
            assert again.vase_bottom.value() == 6, "the thickness of the bottom is remembered"
            assert again.user_values()["bottom_layers"] == 6
            assert "6 layers thick" in again.info.text()
            assert "Vase mode prints one wall" in again.info.text()
        finally:
            again.close()
    finally:
        dlg.close()
        win.close()


def test_vase_mode_over_more_than_one_part_says_so(library):
    """Cura spirals every part of a print on its own, so a vase mode over a part list of more
    than one part only warns - and with one part it keeps quiet about it."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QWidget
    QApplication.instance() or QApplication(sys.argv[:1])
    from volura.settings import qsettings
    from volura.slice_dialog import SliceDialog

    class Prefs:
        q = qsettings()
        slice_printer, slice_variant = "testprinter", ""
        slice_material, slice_quality = "", ""
        slice_infill, slice_infill_pattern = 20, ""
        slice_support, slice_adhesion = 0, ""
        slice_paint, slice_changes, slice_change_command = 1.0, "", ""

    class Window(QWidget):
        settings = Prefs()

    win = Window()
    dlg = SliceDialog(win, library, [], 3)
    try:
        assert not dlg.vase.isChecked() and "parts" not in dlg.info.text()
        dlg.vase.setChecked(True)
        assert "3 parts" in dlg.info.text()
        assert "Vase mode prints one wall" in dlg.info.text(), "the two sayings are one note"
        assert "Build volume" in dlg.info.text()
    finally:
        dlg.close()
        win.close()


def test_the_thumbnail_of_the_slice_dialog_is_remembered(library):
    """File > Slice… > Extras > Thumbnail: a computer that never sliced with one draws the pair
    most printer screens show, and what you choose there is what the next dialog starts with -
    also the Off, which draws nothing at all."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QWidget
    QApplication.instance() or QApplication(sys.argv[:1])
    from volura import gcode_thumbnail
    from volura.settings import qsettings
    from volura.slice_dialog import SliceDialog

    class Prefs:
        q = qsettings()
        slice_printer, slice_variant = "testprinter", ""
        slice_material, slice_quality = "", ""
        slice_infill, slice_infill_pattern = 20, ""
        slice_support, slice_adhesion = 0, ""
        slice_paint, slice_changes, slice_change_command = 1.0, "", ""

    class Window(QWidget):
        settings = Prefs()

    win = Window()
    Prefs.slice_thumbnail = ""                      # nothing was ever chosen on this computer
    dlg = SliceDialog(win, library)
    try:
        assert dlg.thumbnail.currentData() == gcode_thumbnail.DEFAULT
        assert dlg.choice()["thumbnail"] == gcode_thumbnail.DEFAULT
        assert gcode_thumbnail.sizes(dlg.choice()["thumbnail"]) == [(48, 48), (300, 300)]
        off = dlg.thumbnail.findData("off")
        assert off >= 0 and dlg.thumbnail.itemText(off)
        dlg.thumbnail.setCurrentIndex(off)
        assert dlg.choice()["thumbnail"] == "off"
        assert gcode_thumbnail.sizes("off") == [], "Off draws nothing"
        for key, value in dlg.choice().items():     # what the window saves before slicing
            setattr(Prefs, "slice_" + key, value)
        again = SliceDialog(win, library)
        try:
            assert again.thumbnail.currentData() == "off", "the next dialog draws one after all"
            again.thumbnail.setCurrentIndex(again.thumbnail.findData("32x32/300x300"))
            assert again.choice()["thumbnail"] == "32x32/300x300"
            assert gcode_thumbnail.sizes(again.choice()["thumbnail"]) == [(32, 32), (300, 300)]
        finally:
            again.close()
    finally:
        dlg.close()
        win.close()


# ------------------------------------------------------------------ presets of the user


@pytest.fixture
def slice_window():
    """A window with the settings of the last slice, and a store of presets that starts empty.

    The presets live in the settings of this run, like the last choice does, so the store is
    empty here and left empty again: the other tests of this run also open the slice dialog."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QWidget
    QApplication.instance() or QApplication(sys.argv[:1])
    from volura.settings import qsettings

    class Prefs:
        q = qsettings()
        slice_printer, slice_variant = "testprinter", ""
        slice_material, slice_quality = "", ""
        slice_infill, slice_infill_pattern = 20, ""
        slice_support, slice_adhesion = 0, ""
        slice_paint, slice_changes, slice_change_command = 1.0, "", ""

    class Window(QWidget):
        settings = Prefs()

    clear_presets()
    return Window()


def clear_presets():
    """Take the presets and the name chosen last out of the settings again."""
    from volura.settings import qsettings
    q = qsettings()
    for key in ("slice_presets", "slice_preset"):
        q.remove(key)
    q.sync()


def stored_presets() -> list:
    """The presets as they stand in the settings (volura.slice_presets)."""
    from volura.settings import qsettings
    from volura.slice_presets import from_lines
    return from_lines(qsettings().value("slice_presets", []) or [])


def stored_preset_name() -> str:
    """The name of the preset that was chosen last, as it stands in the settings."""
    from volura.settings import qsettings
    return str(qsettings().value("slice_preset", "") or "")


class Ask:
    """Stands in for QInputDialog: answers the question for a name with `name`."""

    def __init__(self, name=""):
        self.name = name
        self.asked = []

    def getText(self, *args, **kwargs):
        self.asked.append(args)
        return self.name, bool(self.name)


class Answer:
    """Stands in for QMessageBox, so a test can answer a question without a dialog."""

    Yes, No = 1, 0

    def __init__(self, answer=1):
        self.answer = answer
        self.asked = []

    def question(self, *args, **kwargs):
        self.asked.append(args)
        return self.answer


def _every_field(dlg):
    """Move every field a preset holds, so there is something to bring back."""
    import volura.slice_dialog as slice_dialog
    dlg.quality.setCurrentIndex(dlg.quality.findData("draft"))
    dlg.infill.setValue(45)
    dlg.support.setCurrentIndex(2)
    dlg.adhesion.setCurrentIndex([k for _label, k in slice_dialog.ADHESION].index("raft"))
    dlg.pattern.setCurrentIndex([k for _label, k in slice_dialog.INFILL_PATTERNS].index(
        "honeycomb"))
    dlg.adaptive.setChecked(True)
    dlg.ironing.setChecked(True)
    dlg.fuzzy.setChecked(True)
    dlg.fuzz.setValue(0.5)
    dlg.walls.setValue(2)


def test_a_preset_keeps_a_choice_and_brings_it_back(slice_window, library, monkeypatch):
    """File > Slice… > Preset: the choice under a name, every field back when the preset is
    chosen again (the Extras included), the colours of the model left alone, and the name back
    in the box the next time when the dialog still holds what the preset holds."""
    import volura.slice_dialog as slice_dialog
    from volura.slice_presets import matches
    win = slice_window
    dlg = slice_dialog.SliceDialog(win, library)
    try:
        assert dlg.preset_name() is None and not dlg.b_preset_delete.isEnabled()
        _every_field(dlg)
        assert dlg.preset_name() is None, "nothing was chosen yet"
        monkeypatch.setattr(slice_dialog, "QInputDialog", Ask("PETG functional"))
        dlg._save_preset()
        assert dlg.preset_name() == "PETG functional" and dlg.b_preset_delete.isEnabled()
        assert stored_preset_name() == "PETG functional"
        kept = stored_presets()
        assert len(kept) == 1 and kept[0]["infill"] == 45 and kept[0]["walls"] == 2
        assert kept[0]["printer"] == "testprinter" and kept[0]["quality"] == "draft"
        assert "paint" not in kept[0] and "changes" not in kept[0], "those are the model's"
        # a field moves on its own: the combo box goes back to "—", the preset stays as it is
        dlg.infill.setValue(20)
        assert dlg.preset_name() is None and not dlg.b_preset_delete.isEnabled()
        assert stored_presets()[0]["infill"] == 45, "the preset keeps its own number"
        assert stored_preset_name() == ""
        dlg.paint_depth.setValue(3.0)
        dlg._set_changes([9.0])
        # and the preset brings every field of its own back
        dlg.preset.setCurrentText("PETG functional")
        assert dlg.preset_name() == "PETG functional", "the colour depth is no preset field"
        assert dlg.infill.value() == 45 and dlg.support.currentIndex() == 2
        assert dlg.adhesion.currentText() == "Raft" and dlg.pattern.currentText() == "Honeycomb"
        assert dlg.quality.currentData() == "draft"
        assert dlg.adaptive.isChecked() and dlg.ironing.isChecked() and dlg.fuzzy.isChecked()
        assert dlg.fuzz.value() == pytest.approx(0.5) and dlg.fuzz.isEnabled()
        assert dlg.walls.value() == 2 and dlg.user_values()["wall_line_count"] == 2
        assert dlg.paint_depth.value() == pytest.approx(3.0), "the depth belongs to the model"
        assert [dlg.changes.item(i).text() for i in range(dlg.changes.count())] == ["9 mm"]
        assert matches(kept[0], dlg.choice()), "the dialog holds what the preset holds"
        # what the window saves before it slices, and the dialog of the next time
        prefs = type(win.settings)
        for key, value in dlg.choice().items():
            setattr(prefs, "slice_" + key, value)
        again = slice_dialog.SliceDialog(win, library)
        try:
            assert again.preset_name() == "PETG functional", "the dialog holds what it held"
            assert again.infill.value() == 45 and again.walls.value() == 2
            again.walls.setValue(4)
            assert again.preset_name() is None and stored_preset_name() == ""
        finally:
            again.close()
    finally:
        dlg.close()
        win.close()
        clear_presets()


def test_saving_over_a_preset_asks(slice_window, library, monkeypatch):
    """A name that is taken is asked about: "no" keeps the old preset, "yes" writes the new
    choice over it, and nothing at all is kept without a name."""
    import volura.slice_dialog as slice_dialog
    win = slice_window
    monkeypatch.setattr(slice_dialog, "QInputDialog", Ask("PLA draft"))
    box = Answer(Answer.No)
    monkeypatch.setattr(slice_dialog, "QMessageBox", box)
    dlg = slice_dialog.SliceDialog(win, library)
    try:
        dlg._save_preset()
        assert not box.asked, "a name that is free is no question"
        assert [p["name"] for p in stored_presets()] == ["PLA draft"]
        assert dlg.preset_name() == "PLA draft"
        dlg.infill.setValue(60)
        assert dlg.preset_name() is None
        dlg._save_preset()
        assert box.asked, "a name that is taken should ask"
        assert len(stored_presets()) == 1 and stored_presets()[0]["infill"] == 20, \
            "saying no keeps the preset as it was"
        box.asked.clear()
        box.answer = Answer.Yes
        dlg._save_preset()
        assert box.asked, "the name is still taken, so it asks again"
        assert len(stored_presets()) == 1 and stored_presets()[0]["infill"] == 60
        assert dlg.preset_name() == "PLA draft" and stored_preset_name() == "PLA draft"
        monkeypatch.setattr(slice_dialog, "QInputDialog", Ask(""))
        dlg.infill.setValue(30)
        dlg._save_preset()
        assert len(stored_presets()) == 1 and stored_presets()[0]["infill"] == 60, \
            "no name, nothing saved"
    finally:
        dlg.close()
        win.close()
        clear_presets()


def test_forgetting_a_preset_asks(slice_window, library, monkeypatch):
    """Delete asks first and only works on a chosen preset; what is on the screen stays."""
    import volura.slice_dialog as slice_dialog
    win = slice_window
    monkeypatch.setattr(slice_dialog, "QInputDialog", Ask("PLA draft"))
    box = Answer(Answer.No)
    monkeypatch.setattr(slice_dialog, "QMessageBox", box)
    dlg = slice_dialog.SliceDialog(win, library)
    try:
        dlg._save_preset()
        dlg.infill.setValue(60)
        dlg.preset.setCurrentText("PLA draft")
        assert dlg.infill.value() == 20, "the preset is back as it was"
        dlg._delete_preset()
        assert box.asked and [p["name"] for p in stored_presets()] == ["PLA draft"], \
            "saying no keeps the preset"
        assert dlg.preset_name() == "PLA draft" and dlg.b_preset_delete.isEnabled()
        assert dlg.infill.value() == 20, "forgetting changes nothing of the choice"
        box.answer = Answer.Yes
        box.asked.clear()
        dlg._delete_preset()
        assert stored_presets() == [] and stored_preset_name() == ""
        assert dlg.preset_name() is None and not dlg.b_preset_delete.isEnabled()
        assert dlg.infill.value() == 20, "the fields keep what the preset gave them"
        box.asked.clear()
        dlg._delete_preset()
        assert not box.asked, 'on "—" there is nothing to ask about'
    finally:
        dlg.close()
        win.close()
        clear_presets()


def test_a_preset_of_a_printer_that_is_no_longer_in_the_library(slice_window, library):
    """The preset of a printer that is gone loads and says so; the fields stay as they are."""
    import volura.slice_dialog as slice_dialog
    from volura.slice_presets import to_lines
    from volura.settings import qsettings
    win = slice_window
    ghost = {"name": "Old machine", "printer": "printer_of_a_past", "infill": 80, "walls": 6}
    q = qsettings()
    q.setValue("slice_presets", to_lines([ghost]))
    q.sync()
    dlg = slice_dialog.SliceDialog(win, library)
    try:
        names = [dlg.preset.itemText(i) for i in range(dlg.preset.count())]
        assert names == ["—", "Old machine"]
        assert dlg.preset_name() is None and not dlg.b_preset_delete.isEnabled()
        dlg.preset.setCurrentText("Old machine")
        assert dlg.infill.value() == 20 and dlg.walls.value() == 0, "nothing was applied"
        assert "no longer in the list" in dlg.info.text()
        assert "Build volume" in dlg.info.text(), "the note sits above what the printer can do"
        assert dlg.b_preset_delete.isEnabled(), "it can still be forgotten"
        assert stored_preset_name() == "Old machine"
        dlg.preset.setCurrentIndex(0)
        assert "no longer in the list" not in dlg.info.text(), "the note goes with the preset"
        assert dlg.infill.value() == 20 and dlg.preset_name() is None
    finally:
        dlg.close()
        win.close()
        clear_presets()


def test_apply_choice_leaves_what_a_preset_does_not_hold(slice_window, library):
    """One code path for the last choice and for a preset, and a key that is not in it - or is
    not a value the field understands - leaves the field alone."""
    import volura.slice_dialog as slice_dialog
    win = slice_window
    dlg = slice_dialog.SliceDialog(win, library)
    try:
        _every_field(dlg)
        dlg.apply_choice({"printer": "testprinter", "infill": "40", "support": None})
        assert dlg.infill.value() == 40, "a number that stands in text is still a number"
        assert dlg.support.currentIndex() == 2, "a field without a value in it is left alone"
        assert dlg.walls.value() == 2 and dlg.fuzz.value() == pytest.approx(0.5)
        assert dlg.adhesion.currentText() == "Raft" and dlg.ironing.isChecked()
        dlg.apply_choice({"printer": "dual", "infill": 12})
        assert dlg.printer_box.currentData() == "dual", "another printer of the same maker"
        assert dlg.walls.value() == 2 and dlg.pattern.currentText() == "Honeycomb"
        dlg.apply_choice({"adhesion": "glue", "infill_pattern": "nonsense", "walls": "many",
                          "fuzz": None, "printer": "testprinter"})
        assert dlg.adhesion.currentText() == "Raft" and dlg.pattern.currentText() == "Honeycomb"
        assert dlg.walls.value() == 2 and dlg.fuzz.value() == pytest.approx(0.5)
    finally:
        dlg.close()
        win.close()
        clear_presets()


def test_a_preset_keeps_the_seam_and_vase_mode(slice_window, library, monkeypatch):
    """The two new Extras ride along with a preset: saved with it, back when the preset is chosen
    again, and back with the fields standing aside again when the preset has vase mode."""
    import volura.slice_dialog as slice_dialog
    from volura.slice_presets import matches
    seams = [k for _label, k, _extra in slice_dialog.SEAMS]
    win = slice_window
    monkeypatch.setattr(slice_dialog, "QInputDialog", Ask("Vase nad"))
    dlg = slice_dialog.SliceDialog(win, library)
    try:
        dlg.walls.setValue(3)
        dlg.seam.setCurrentIndex(seams.index("random"))
        dlg.vase.setChecked(True)
        dlg._save_preset()
        assert dlg.preset_name() == "Vase nad"
        kept = stored_presets()
        assert kept[0]["seam"] == "random" and kept[0]["vase"] is True
        dlg.seam.setCurrentIndex(0)
        dlg.vase.setChecked(False)
        assert dlg.preset_name() is None, "the dialog moved away from the preset"
        dlg.preset.setCurrentText("Vase nad")
        assert dlg.seam.currentText() == "Random" and dlg.choice()["seam"] == "random"
        assert dlg.vase.isChecked(), "the fields are back the way the preset has them"
        assert not dlg.walls.isEnabled() and "wall_line_count" not in dlg.user_values()
        assert dlg.user_values()["z_seam_type"] == "random"
        assert matches(kept[0], dlg.choice())
    finally:
        dlg.close()
        win.close()
        clear_presets()


def test_an_older_choice_leaves_the_seam_and_vase_mode_alone(slice_window, library):
    """A choice of a Volura that knows nothing about the seam or vase mode - the last choice of
    the settings or an old preset - applies everything it does hold and leaves those two fields
    standing where they are."""
    import volura.slice_dialog as slice_dialog
    from volura.slice_presets import matches
    seams = [k for _label, k, _extra in slice_dialog.SEAMS]
    win = slice_window
    dlg = slice_dialog.SliceDialog(win, library)
    try:
        dlg.seam.setCurrentIndex(seams.index("sharpest_corner"))
        dlg.vase.setChecked(True)
        dlg.support.setCurrentIndex(1)                # support, so the style has something to say
        dlg.support_style.setCurrentIndex(1)          # Tree
        old = {"printer": "testprinter", "infill": 80, "walls": 5}
        dlg.apply_choice(old)
        assert dlg.infill.value() == 80 and dlg.walls.value() == 5, "the rest is applied"
        assert dlg.seam.currentText() == "Sharpest corner" and dlg.vase.isChecked()
        assert dlg.user_values()["z_seam_corner"] == "z_seam_corner_weighted"
        assert not dlg.infill.isEnabled(), "the vase still stands aside, as it did"
        assert dlg.support_style.currentText() == "Tree", "an old choice has no style to give"
        assert matches(dict(old, name="old"), dlg.choice()), \
            "the old preset matches whatever the two new fields say"
        dlg.apply_choice({"printer": "testprinter", "seam": "nonsense", "vase": "yes",
                          "support_style": "sideways"})
        assert dlg.seam.currentText() == "Sharpest corner", "an unknown seam is left alone"
        assert dlg.support_style.currentText() == "Normal", "unknown style is what Cura grows"
    finally:
        dlg.close()
        win.close()
        clear_presets()


def test_the_presets_survive_the_settings_of_the_window(slice_window, library, monkeypatch):
    """The presets and the name chosen last are kept like every other preference: a new
    Settings reads them, and what the window saves does not lose them again."""
    import volura.slice_dialog as slice_dialog
    from volura.app import Settings
    win = slice_window
    monkeypatch.setattr(slice_dialog, "QInputDialog", Ask("PLA draft"))
    dlg = slice_dialog.SliceDialog(win, library)
    try:
        dlg.walls.setValue(3)
        dlg._save_preset()
        kept = Settings()
        assert [p["name"] for p in kept.slice_presets] == ["PLA draft"]
        assert kept.slice_presets[0]["walls"] == 3 and kept.slice_preset == "PLA draft"
        kept.save()
        assert [p["name"] for p in Settings().slice_presets] == ["PLA draft"]
        assert Settings().slice_preset == "PLA draft"
    finally:
        dlg.close()
        win.close()
        clear_presets()


# ------------------------------------------------------------------ reading it all at once

def _everything(lib):
    return (lib.machines, [(p.id, p.name, p.metadata, p.values) for p in lib.qualities],
            [(p.id, p.metadata, p.values) for p in lib.variants],
            [(p.id, p.metadata, p.values) for p in lib.materials])


def test_load_reads_what_the_lazy_library_reads(library):
    lazy = _everything(cura_profiles.Library(library.root))
    assert library.load() is False
    assert _everything(library) == lazy


def test_load_keeps_a_cache_and_reads_it_back(library, tmp_path):
    cache = str(tmp_path / "cache" / "profiles.cache")
    assert library.load(cache, "1.0") is False, "there was no cache yet"
    again = cura_profiles.Library(library.root)
    assert again.load(cache, "1.0") is True, "the cache was not used"
    assert _everything(again) == _everything(library)
    st = _choose(again)                                     # and it slices the same
    assert st.global_settings()["layer_height"] == pytest.approx(0.2)


def test_a_cache_of_another_version_or_a_broken_one_is_read_again(library, tmp_path):
    cache = str(tmp_path / "profiles.cache")
    library.load(cache, "1.0")
    assert cura_profiles.Library(library.root).load(cache, "1.1") is False
    assert cura_profiles.Library(library.root).load(cache, "1.1") is True, "not written anew"
    with open(cache, "wb") as fh:
        fh.write(b"not a cache")
    fresh = cura_profiles.Library(library.root)
    assert fresh.load(cache, "1.1") is False
    assert _everything(fresh) == _everything(library)


def test_a_cache_is_read_again_when_the_profiles_change(library, tmp_path):
    cache = str(tmp_path / "profiles.cache")
    library.load(cache)
    folder = os.path.join(library.root, "quality")
    st = os.stat(folder)
    os.utime(folder, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    assert cura_profiles.Library(library.root).load(cache) is False


def test_a_cache_that_cannot_be_written_is_no_problem(library, tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    assert library.load(str(blocker / "sub" / "profiles.cache")) is False
    assert library.machines


# ------------------------------------------------------------------ the real profiles

REAL = slicer.find_resources()
needs_real = pytest.mark.skipif(REAL is None, reason="no Cura profiles (tools/fetch_curaengine.py)")


@pytest.fixture(scope="module")
def real():
    return cura_profiles.Library(REAL)


@needs_real
def test_the_real_library_has_hundreds_of_printers(real):
    assert len(real.machines) > 400
    makers = {m[2] for m in real.machines}
    assert {"Creality3D", "Prusa3D", "Ultimaker B.V."} & makers


@needs_real
def test_the_ender_3_slices_at_standard_quality_with_its_own_settings(real):
    p = real.printer("creality_ender3")
    v = p.default_variant()
    m = p.default_material(v)
    assert v.name == "0.4mm Nozzle" and m.id == "generic_pla_175"
    q = p.default_quality(v, m)
    assert q == "standard"
    st = p.stacks(v, m, q)
    g, e = st.global_settings(), st.extruder_settings(0)
    assert g["layer_height"] == pytest.approx(0.2)
    assert g["machine_width"] == pytest.approx(235)
    assert e["line_width"] == pytest.approx(0.4)
    assert e["wall_thickness"] == pytest.approx(0.8)
    assert e["material_diameter"] == pytest.approx(1.75)
    assert g["adhesion_type"] in ("skirt", "brim", "raft", "none")


@needs_real
def test_the_seam_and_vase_mode_speak_curas_own_settings():
    """File > Slice… > Extras: the seam and vase mode name what Cura's own fdmprinter definition
    names, with the values that definition offers; <i>Profile</i> names nothing."""
    path = os.path.join(REAL, "definitions", "fdmprinter.def.json")
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    settings = {}

    def walk(children):
        for key, spec in (children or {}).items():
            settings[key] = spec
            walk(spec.get("children"))

    walk(doc.get("settings"))
    import volura.slice_dialog as slice_dialog
    wanted = [dict(extra, z_seam_type=kind) if kind else dict(extra)
              for _label, kind, extra in slice_dialog.SEAMS]
    assert wanted[0] == {}, "Profile says nothing at all"
    for got in wanted[1:]:
        for key, value in got.items():
            assert key in settings, f"{key} is no setting of fdmprinter"
            assert settings[key]["type"] == "enum", key
            assert value in settings[key]["options"], f"{key} has nothing called {value}"
    spiral = settings["magic_spiralize"]
    assert spiral["type"] == "bool" and spiral["default_value"] is False, "vase mode spirals"
    # the thickness of the bottom under a vase, which is what vase mode leaves to the profile
    for key in ("bottom_layers", "initial_bottom_layers"):
        spec = settings[key]
        assert spec["type"] == "int", key
        assert float(spec.get("minimum", 0)) <= 0.0, key
        assert float(spec.get("maximum", slice_dialog.BOTTOM_MAX)) >= slice_dialog.BOTTOM_MAX, key
