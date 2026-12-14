"""The CAM workspace in the window: the job on the screen, over the model.

`volura/cam_window.py` is where the job of `volura/cam_job.py` is changed: the stock, the
cutters in the mill and the operations in the order they are cut. These tests open it on a
box in the CNC tab, add a cutter and two passes through the same code the buttons use,
compute in the background and check that the tree loses its stale marks, that a changed
step-down marks only its own operation and stops the G-code from being saved, that the file
written is the one `cam_job.gcode` gives, that moving, duplicating and removing change the
tree and the job alike, that a cutter in use stays, that the job travels with the document,
that **Simulate** shows the stock as the job leaves it over the model and takes it away
again when a number changes, a recompute runs or the window closes, and that closing the
window takes the toolpaths away from the model.

Run with:  python -m pytest tests/test_cam_window.py
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication, Qt  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from volura import app as app_module, cam_job, cam_tools, cam_window, fileio, ops, workspaces  # noqa: E402
from volura.mill3d_dialog import FINISH_COLOR, ROUGH_COLOR  # noqa: E402
from volura.model import Document  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])


class FakeBox:
    """The message boxes of the window, collected instead of shown."""

    def __init__(self):
        self.asked = []

    def critical(self, *args, **kwargs):
        self.asked.append(("critical",) + args[1:])

    def information(self, *args, **kwargs):
        self.asked.append(("information",) + args[1:])

    def warning(self, *args, **kwargs):
        self.asked.append(("warning",) + args[1:])


class FakeSave:
    """QFileDialog.getSaveFileName, answering with the path a test chose."""

    def __init__(self, path):
        self.path = str(path)

    def getSaveFileName(self, *args, **kwargs):
        return self.path, "G-code for a mill (*.nc *.gcode *.gc)"


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    monkeypatch.setattr(app_module, "autosave_path", lambda: str(tmp_path / "autosave.volura"))
    box = FakeBox()
    monkeypatch.setattr(app_module, "QMessageBox", box)
    monkeypatch.setattr(cam_window, "QMessageBox", box)
    w = app_module.MainWindow()
    w.box = box
    w.doc.dirty = False
    QCoreApplication.processEvents()
    yield w
    w.doc.dirty = False
    if getattr(w, "_cam_workspace", None) is not None:
        w._cam_workspace.done(0)
    w.close()


def cnc_3d(w):
    """The window in the CNC tab, with the model on the screen."""
    w.set_workspace(workspaces.CNC)
    w.set_mode("3d")
    return w


def box_model(w, size=(20.0, 20.0, 8.0)):
    ops.group_from_manifold(w.doc, mf.Manifold.cube(size), "#88aacc", "Block")
    return w


def slot_model(w):
    """A box with a slot in its top that a 6 mm cutter cannot get into."""
    solid = (mf.Manifold.cube((20.0, 20.0, 8.0))
             - mf.Manifold.cube((4.0, 12.0, 6.0)).translate((8.0, 4.0, 3.0)))
    ops.group_from_manifold(w.doc, solid, "#88aacc", "Block")
    return w


def workspace(w, margin=12.0, model=box_model):
    """The CAM workspace of the window on a model with one box, with a stock wider than it."""
    model(w)
    cw = w.cam_workspace()
    assert cw is not None
    cw.show()
    select(cw, cw.tree.topLevelItem(0))
    cw.s_margin.setValue(margin)
    return cw


def select(cw, item):
    """Pick an item of the tree, the way a click does."""
    cw.tree.setCurrentItem(item)


def op_item(cw, index):
    """The tree item of the operation with this place in the job."""
    return cw.tree.topLevelItem(2).child(index)


def names(cw):
    """What the operations of the tree are called, without the "!" of the stale ones."""
    tree = cw.tree.topLevelItem(2)
    return [tree.child(i).text(0).removeprefix("! ") for i in range(tree.childCount())]


def marks(cw):
    """The text of every operation in the tree, with the "!" where there is one."""
    tree = cw.tree.topLevelItem(2)
    return [tree.child(i).text(0) for i in range(tree.childCount())]


def computed(cw):
    """The workspace with every operation that is on computed over the model."""
    job = cw.compute()
    assert job.wait(), job.error
    assert job.error is None, job.error
    return cw


def job_of(cw):
    """A job of the workspace: a flat 6 mm cutter, roughing and then finishing."""
    flat = cw.add_cutter("flat", 6.0, "6 mm")
    rough = cw.add_operation(cam_job.ROUGH_3D)
    finish = cw.add_operation(cam_job.FINISH_3D)
    assert flat.diameter == 6.0 and flat.kind == "flat"
    assert [op.kind for op in cw.job.operations] == [cam_job.ROUGH_3D, cam_job.FINISH_3D]
    return rough, finish


# ------------------------------------------------------------------ the command

def test_the_command_is_only_there_in_the_cnc_tab_with_the_model(win):
    assert not win.a_cam_workspace.isVisible()
    cnc_3d(win)
    assert win.a_cam_workspace.isVisible()
    win.set_mode("2d")
    assert not win.a_cam_workspace.isVisible()
    win.set_mode("3d")
    win.set_workspace(workspaces.DESIGN)
    assert not win.a_cam_workspace.isVisible()


def test_the_command_opens_one_workspace_and_lets_it_go(win):
    cnc_3d(win)
    box_model(win)
    first = win.cam_workspace()
    assert win._cam_workspace is first
    assert win.cam_workspace() is first
    first.done(0)
    assert win._cam_workspace is None


# ------------------------------------------------------------------ the tree and the job

def test_the_tree_has_the_stock_the_cutters_and_the_operations(win):
    cnc_3d(win)
    box_model(win)
    cw = win.cam_workspace()
    cw.show()
    top = cw.tree.topLevelItem
    assert [top(i).text(0) for i in range(cw.tree.topLevelItemCount())] == \
        ["Stock", "Cutters", "Operations"]
    rough, finish = job_of(cw)
    assert cw.tree.topLevelItem(1).childCount() == 1
    assert names(cw) == [rough.name, finish.name]
    assert marks(cw) == ["! " + rough.name, "! " + finish.name]   # nothing is computed yet
    assert cw.job.operations[0].tool_id == cw.job.tools[0].id


def test_compute_gives_toolpaths_and_no_stale_mark(win):
    cnc_3d(win)
    cw = workspace(win)
    rough, finish = job_of(cw)
    assert not cw.b_save.isEnabled()
    computed(cw)
    assert rough.result and rough.result["paths"]
    assert finish.result and finish.result["paths"]
    assert marks(cw) == [rough.name, finish.name]
    assert cw.b_save.isEnabled()
    assert "cutting" in cw.summary.text()
    select(cw, op_item(cw, 0))
    assert len(win.view.overlay_lines) == len(rough.result["paths"])


def test_changing_the_step_down_marks_only_that_operation(win):
    cnc_3d(win)
    cw = workspace(win)
    rough, finish = job_of(cw)
    computed(cw)
    select(cw, op_item(cw, 0))
    cw.o_step_down.setValue(1.0)
    assert rough.params["step_down"] == 1.0
    assert rough.stale and not finish.stale
    assert marks(cw) == ["! " + rough.name, finish.name]
    assert not cw.b_save.isEnabled()
    computed(cw)
    assert marks(cw) == [rough.name, finish.name]
    assert cw.b_save.isEnabled()


def test_the_stock_marks_every_operation_and_the_cutter_the_ones_that_use_it(win):
    cnc_3d(win)
    cw = workspace(win)
    rough, finish = job_of(cw)
    computed(cw)
    select(cw, cw.tree.topLevelItem(0))
    cw.s_margin.setValue(20.0)
    assert cw.job.stock.margin == 20.0 and rough.stale and finish.stale
    computed(cw)
    select(cw, cw.tree.topLevelItem(1).child(0))
    cw.t_diameter.setValue(4.0)
    assert cw.job.tools[0].diameter == 4.0 and rough.stale and finish.stale


def test_the_tick_of_an_operation_switches_it_off(win):
    cnc_3d(win)
    cw = workspace(win)
    rough, finish = job_of(cw)
    computed(cw)
    op_item(cw, 1).setCheckState(0, Qt.Unchecked)
    assert finish.enabled is False and rough.enabled is True
    assert names(cw) == [rough.name, finish.name]        # off, but still in the job
    assert cam_job.gcode(cw.job).count("; " + finish.name) == 0
    assert cw.b_save.isEnabled()


def test_up_down_duplicate_and_remove_change_the_tree_and_the_job(win):
    cnc_3d(win)
    cw = workspace(win)
    rough, finish = job_of(cw)
    select(cw, op_item(cw, 1))
    assert cw.move_up()
    assert [op.id for op in cw.job.operations] == [finish.id, rough.id]
    assert names(cw) == [finish.name, rough.name]
    assert not cw.move_up()                       # it is the first one now
    copy = cw.duplicate()
    assert copy is not None and copy.kind == cam_job.FINISH_3D and copy.stale
    assert len(cw.job.operations) == 3 and cw.tree.topLevelItem(2).childCount() == 3
    assert names(cw)[1] == f"{finish.name} (copy)"
    assert cw.remove()
    assert len(cw.job.operations) == 2 and cw.tree.topLevelItem(2).childCount() == 2


def test_a_cutter_an_operation_uses_stays_and_says_why(win):
    cnc_3d(win)
    cw = workspace(win)
    rough, finish = job_of(cw)
    select(cw, cw.tree.topLevelItem(1).child(0))
    assert not cw.remove()
    assert cw.job.tool(rough.tool_id) is not None
    assert win.box.asked and win.box.asked[-1][0] == "warning"
    assert "6 mm" in win.box.asked[-1][2]
    select(cw, op_item(cw, 0))
    assert cw.remove()
    select(cw, cw.tree.topLevelItem(1).child(0))
    assert not cw.remove()                       # the finishing pass still uses it
    select(cw, op_item(cw, 0))
    assert cw.remove()
    select(cw, cw.tree.topLevelItem(1).child(0))
    assert cw.remove()
    assert cw.job.tools == []
    assert cw.tree.topLevelItem(1).childCount() == 0


# ------------------------------------------------------------------ the result

def test_saving_writes_the_gcode_of_the_job(win, tmp_path, monkeypatch):
    cnc_3d(win)
    cw = workspace(win)
    job_of(cw)
    computed(cw)
    path = tmp_path / "job.nc"
    monkeypatch.setattr(cam_window, "QFileDialog", FakeSave(path))
    assert cw.save() == str(path)
    assert path.read_text(encoding="utf-8") == cam_job.gcode(win.doc.cam)
    assert str(path) in win.hint.text()


def test_saving_is_refused_while_something_is_stale(win, tmp_path, monkeypatch):
    cnc_3d(win)
    cw = workspace(win)
    job_of(cw)
    computed(cw)
    cw.job.set_param(cw.job.operations[0].id, "step_down", 1.5)
    cw.refresh()
    assert not cw.can_save() and not cw.b_save.isEnabled()
    monkeypatch.setattr(cam_window, "QFileDialog", FakeSave(tmp_path / "never.nc"))
    assert cw.save() is None
    assert not (tmp_path / "never.nc").exists()


# ------------------------------------------------------------------ the document

def test_an_edit_makes_the_document_dirty_and_a_save_keeps_the_job(win, tmp_path):
    cnc_3d(win)
    cw = workspace(win)
    rough, _finish = job_of(cw)
    assert win.doc.dirty
    path = str(tmp_path / "job.volura")
    fileio.save_document(win.doc, path)
    other = Document()
    fileio.load_document(other, path)
    assert cam_job.to_dict(other.cam) == cam_job.to_dict(win.doc.cam)
    assert other.cam.operations[0].name == rough.name


def test_an_empty_job_can_be_opened_and_computed(win):
    cnc_3d(win)
    box_model(win)
    cw = win.cam_workspace()
    cw.show()
    assert cw.job.tools == [] and cw.job.operations == []
    assert not cw.b_save.isEnabled() and cw.can_save() is False
    assert cw.summary.text() == "Nothing is computed yet."
    computed(cw)                       # nothing to compute: no note, no paths, no crash
    assert win.view.overlay_lines == []
    assert cw.move_up() is False and cw.duplicate() is None and cw.remove() is False


def test_an_operation_without_a_cutter_says_so_and_stays(win):
    cnc_3d(win)
    cw = workspace(win)
    op = cw.add_operation(cam_job.ROUGH_3D)
    op.tool_id = 99
    job = cw.compute()
    assert job.wait() and job.error is None, job.error
    assert cw.job.operation(op.id).stale
    assert "cutter" in cw.summary.text()
    assert not cw.b_save.isEnabled()


def test_a_2_5d_operation_of_an_empty_worksheet_says_so(win):
    cnc_3d(win)
    cw = workspace(win)
    op = cw.add_operation(cam_job.MILL_2D)
    assert op.kind == cam_job.MILL_2D and cw.o_compensate is not None
    job = cw.compute()
    assert job.wait() and job.error is None, job.error
    assert cw.job.operation(op.id).stale
    assert "worksheet" in cw.summary.text()
    assert win.view.overlay_lines == []


# ------------------------------------------------------------------ waterline and rest

def test_the_waterline_operation_has_its_own_numbers(win):
    """The "Add operation" menu has a waterline: the pass comes with the step down and the
    minimum slope it works with, and a change to either marks it stale."""
    cnc_3d(win)
    cw = workspace(win)
    job_of(cw)
    walls = cw.add_operation(cam_job.WATERLINE_3D)
    assert walls.kind == cam_job.WATERLINE_3D and walls.name in names(cw)
    assert cw.o_kind.text() == "Waterline"
    assert cw.o_step_down.value() == 0.5 and cw.o_slope.value() == 30.0
    cw.o_slope.setValue(45.0)
    assert walls.params["min_slope"] == 45.0 and walls.stale
    assert marks(cw)[-1] == "! " + walls.name


def test_the_rest_operation_rests_from_a_cutter_of_the_job(win):
    """The rest operation comes with the numbers of the roughing and with a combo of the
    cutters of the job: its first entry lets it rest from the roughing before it."""
    cnc_3d(win)
    cw = workspace(win)
    job_of(cw)
    rest = cw.add_operation(cam_job.REST_3D)
    assert cw.o_kind.text() == "Rest roughing"
    assert (cw.o_step_down.value(), cw.o_stepover.value(), cw.o_leave.value()) == (2.0, 40.0, 0.3)
    assert cw.o_before.count() == 1 + len(cw.job.tools)
    assert cw.o_before.currentData() == 0 and rest.params["previous_tool"] == 0
    cw.o_before.setCurrentIndex(1)
    assert rest.params["previous_tool"] == cw.job.tools[0].id and rest.stale


def test_the_pencil_operation_follows_a_cutter_of_the_job(win):
    """The pencil operation comes with the numbers of a finishing pass, with the tolerance of
    the corners it follows and with a combo of the cutters: its first entry lets it follow the
    finishing before it."""
    cnc_3d(win)
    cw = workspace(win)
    job_of(cw)
    passes = cw.add_operation(cam_job.PENCIL_3D)
    assert cw.o_kind.text() == "Pencil"
    assert cw.o_stepover.value() == 0.3 and cw.o_tol.value() == 0.05
    assert cw.o_before.count() == 1 + len(cw.job.tools)
    assert cw.o_before.currentData() == 0 and passes.params["previous_tool"] == 0
    cw.o_before.setCurrentIndex(1)
    assert passes.params["previous_tool"] == cw.job.tools[0].id and passes.stale
    cw.o_tol.setValue(0.1)
    assert passes.params["tol"] == pytest.approx(0.1) and passes.stale


def test_a_waterline_and_a_rest_of_a_job_compute_and_draw(win):
    """A job with a roughing, a rest and a waterline computes over the model, and the preview
    colours the rest as the roughing and the waterline as the finishing."""
    cnc_3d(win)
    cw = workspace(win, model=slot_model)
    cw.add_cutter("flat", 6.0, "6 mm")
    rough = cw.add_operation(cam_job.ROUGH_3D)
    cw.add_cutter("flat", 3.0, "3 mm")
    rest = cw.add_operation(cam_job.REST_3D)
    walls = cw.add_operation(cam_job.WATERLINE_3D)
    computed(cw)
    assert rough.result["paths"] and rest.result["paths"] and walls.result["paths"]
    assert marks(cw) == [rough.name, rest.name, walls.name]
    select(cw, op_item(cw, 1))
    assert {line[1] for line in win.view.overlay_lines} == {ROUGH_COLOR}
    select(cw, op_item(cw, 2))
    assert {line[1] for line in win.view.overlay_lines} == {FINISH_COLOR}


def test_the_offset_operation_has_the_numbers_of_the_roughing(win):
    """The "Add operation" menu has an offset roughing: it comes with the step down, the
    stepover and the stock to leave of the roughing, and a change to any of them marks it
    stale."""
    cnc_3d(win)
    cw = workspace(win)
    job_of(cw)
    offset = cw.add_operation(cam_job.OFFSET_3D)
    assert cw.o_kind.text() == "Offset roughing" and offset.name in names(cw)
    assert (cw.o_step_down.value(), cw.o_stepover.value(), cw.o_leave.value()) == (2.0, 40.0, 0.3)
    cw.o_leave.setValue(0.5)
    assert offset.params["leave"] == pytest.approx(0.5) and offset.stale
    assert marks(cw)[-1] == "! " + offset.name


def test_an_offset_roughing_of_a_job_computes_and_draws_as_a_roughing(win):
    """A job with an offset roughing over the slot box computes it, and the preview colours
    its rings as the roughing and not as the finishing."""
    cnc_3d(win)
    cw = workspace(win, model=slot_model)
    cw.add_cutter("flat", 6.0, "6 mm")
    offset = cw.add_operation(cam_job.OFFSET_3D)
    computed(cw)
    assert offset.result["paths"] and not offset.stale
    select(cw, op_item(cw, 0))
    assert {line[1] for line in win.view.overlay_lines} == {ROUGH_COLOR}


# ------------------------------------------------------------------ closing and the preview

def test_closing_the_workspace_clears_the_preview(win):
    cnc_3d(win)
    cw = workspace(win)
    job_of(cw)
    computed(cw)
    assert win.view.overlay_lines
    cw.done(0)
    assert win.view.overlay_lines == []
    assert cw._closed


def test_the_preview_shows_the_selected_operation_or_all_of_them(win):
    cnc_3d(win)
    cw = workspace(win)
    rough, finish = job_of(cw)
    computed(cw)
    select(cw, op_item(cw, 0))
    assert len(win.view.overlay_lines) == len(rough.result["paths"])
    cw.b_show_all.setChecked(True)
    assert len(win.view.overlay_lines) == (len(rough.result["paths"])
                                          + len(finish.result["paths"]))


# ------------------------------------------------------------------ the simulation

def simulate_on(cw):
    """Check Simulate and wait for the background job to hand its result over."""
    cw.b_simulate.setChecked(True)
    job = cw._sim_job
    assert job.wait(), job.error
    assert job.error is None, job.error
    return cw


def test_simulate_waits_for_a_computed_job(win):
    cnc_3d(win)
    cw = workspace(win)
    job_of(cw)
    assert not cw.b_simulate.isEnabled()          # nothing is computed yet
    computed(cw)
    assert cw.b_simulate.isEnabled()


def test_simulate_shows_the_stock_over_the_model(win):
    cnc_3d(win)
    cw = workspace(win)
    job_of(cw)
    computed(cw)
    simulate_on(cw)
    assert win.view.overlay_solid is not None     # the stock stands over the model
    assert win.view.overlay_lines == []           # instead of the paths
    assert "cm3" in cw.summary.text()
    assert cw._sim_summary["removed_mm3"] > 0
    assert cw._sim_summary["gouges"] == 0


def test_a_changed_number_takes_the_simulation_away(win):
    cnc_3d(win)
    cw = workspace(win)
    job_of(cw)
    computed(cw)
    simulate_on(cw)
    select(cw, op_item(cw, 0))
    cw.o_step_down.setValue(1.0)
    assert not cw.b_simulate.isChecked()
    assert win.view.overlay_solid is None
    assert win.view.overlay_lines                 # the paths are back


def test_a_recompute_takes_the_simulation_away(win):
    cnc_3d(win)
    cw = workspace(win)
    job_of(cw)
    computed(cw)
    simulate_on(cw)
    assert win.view.overlay_solid is not None
    computed(cw)                                  # Compute again: the tick goes off
    assert not cw.b_simulate.isChecked()
    assert win.view.overlay_solid is None
    assert win.view.overlay_lines                 # the paths are back


def test_closing_the_workspace_clears_the_simulation(win):
    cnc_3d(win)
    cw = workspace(win)
    job_of(cw)
    computed(cw)
    simulate_on(cw)
    assert win.view.overlay_solid is not None
    cw.done(0)
    assert win.view.overlay_solid is None


# ------------------------------------------------------------------ the cutter library

def library_file(win, monkeypatch, tmp_path):
    """The library file of this test, in its own folder: nothing of the user's is touched."""
    monkeypatch.setenv("VOLURA_SETTINGS_FILE", str(tmp_path / "volura.ini"))
    return cam_tools.library_file()


def test_picking_a_cutter_from_the_library_adds_it_to_the_job(win, monkeypatch, tmp_path):
    library_file(win, monkeypatch, tmp_path)
    cnc_3d(win)
    box_model(win)
    cw = win.cam_workspace()
    cw.show()
    action = next(a for a in cw.library_menu.actions()
                  if "6 mm flat" in a.text())
    action.trigger()
    assert cw.job.tools and cw.job.tools[-1].name == "6 mm flat"
    assert cw.job.tools[-1].diameter == 6.0 and cw.job.tools[-1].flutes == 2
    assert cw.selected == ("tool", cw.job.tools[-1].id)
    assert win.doc.dirty


def test_the_material_of_the_stock_and_the_feeds_of_an_operation(win, monkeypatch, tmp_path):
    library_file(win, monkeypatch, tmp_path)
    cnc_3d(win)
    cw = workspace(win)
    flat = cw.add_cutter("flat", 6.0, "6 mm")
    op = cw.add_operation(cam_job.ROUGH_3D)
    assert cw.job.stock.material == "softwood"
    select(cw, cw.tree.topLevelItem(0))
    index = cw.s_material.findData("aluminium")
    assert index >= 0
    cw.s_material.setCurrentIndex(index)
    assert cw.job.stock.material == "aluminium"
    select(cw, op_item(cw, 0))
    cw.o_feeds.click()
    want = cam_tools.feeds_speeds(flat, "aluminium")
    assert op.params["rpm"] == want["rpm"] and op.params["feed"] == want["feed"]
    assert op.params["step_down"] == want["step_down"] and op.stale
    assert "chip" in win.hint.text()


def test_a_cutter_is_saved_to_the_library_and_comes_back(win, monkeypatch, tmp_path):
    path = library_file(win, monkeypatch, tmp_path)
    cnc_3d(win)
    box_model(win)
    cw = win.cam_workspace()
    cw.show()
    flat = cw.add_cutter("flat", 4.0, "Test cutter")
    select(cw, cw.tree.topLevelItem(1).child(0))
    cw.t_save.click()
    assert os.path.exists(path)
    back = cam_tools.Library.load()
    assert any(t.name == "Test cutter" and t.diameter == 4.0 for t in back.tools)
    action = next(a for a in cw.library_menu.actions() if "Test cutter" in a.text())
    action.trigger()
    assert cw.job.tools[-1].name == "Test cutter" and cw.job.tools[-1].diameter == 4.0


def test_the_library_dialog_adds_duplicates_and_removes(win, monkeypatch, tmp_path):
    library_file(win, monkeypatch, tmp_path)
    dialog = cam_window.CamToolLibraryDialog()
    dialog.show()
    assert dialog.list.count() == 8                      # the default library
    dialog.f_name.setText("Dialog cutter")
    dialog.f_diameter.setValue(2.0)
    added = dialog.add_picked()
    assert added is not None and dialog.list.count() == 9
    copy = dialog.duplicate_picked()
    assert copy is not None and copy.name != added.name and dialog.list.count() == 10
    assert dialog.remove_picked() and dialog.remove_picked()
    assert dialog.list.count() == 8
    dialog.done(0)
    assert any(t.name == "Dialog cutter" for t in cam_tools.Library.load().tools)

def test_adaptive_clearing_has_a_max_engagement_that_recuts(win):
    """The "Add operation" menu has adaptive clearing: the numbers of the roughing plus the
    max engagement, 0 % (automatic) at first; a change marks it stale, and the job computes
    it and draws it as a roughing."""
    cnc_3d(win)
    cw = workspace(win, model=slot_model)
    cw.add_cutter("flat", 6.0, "6 mm")
    adaptive = cw.add_operation(cam_job.ADAPTIVE_3D)
    assert cw.o_kind.text() == "Adaptive clearing" and adaptive.name in names(cw)
    assert (cw.o_step_down.value(), cw.o_stepover.value(), cw.o_leave.value()) == (2.0, 40.0, 0.3)
    assert cw.o_engagement.value() == 0.0
    computed(cw)
    assert adaptive.result["paths"] and not adaptive.stale
    cw.o_engagement.setValue(30.0)
    assert adaptive.params["max_engagement"] == pytest.approx(0.3) and adaptive.stale
    computed(cw)
    select(cw, op_item(cw, 0))
    assert {line[1] for line in win.view.overlay_lines} == {ROUGH_COLOR}
