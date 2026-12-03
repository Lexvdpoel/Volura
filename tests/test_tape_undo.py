"""Issue #7: the Tape Measure keeps working after Undo takes back the guide point it made."""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_guides import click, draw_rect, win  # noqa: E402,F401


def test_the_tape_measures_again_after_undo(win):  # noqa: F811
    draw_rect(win)
    win.set_tool("tape")
    tape = win.view.tools["tape"]
    click(tape, win, [40.0, 0.0, 0.0])
    click(tape, win, [40.0, 30.0, 0.0])
    assert len(win.doc.guides) == 1
    win.undo()
    assert len(win.doc.guides) == 0
    assert win.view.tool is tape
    click(tape, win, [0.0, 0.0, 0.0])
    assert tape.a is not None, "after Undo a click starts a new measurement"
    click(tape, win, [0.0, 30.0, 0.0])
    assert len(win.doc.guides) == 1, "and the second click places a guide point again"


def test_the_tape_measures_again_after_undo_halfway(win):  # noqa: F811
    draw_rect(win)
    win.set_tool("tape")
    tape = win.view.tools["tape"]
    click(tape, win, [40.0, 0.0, 0.0])
    click(tape, win, [40.0, 30.0, 0.0])
    click(tape, win, [0.0, 0.0, 0.0])           # the start of the next measurement
    win.undo()
    click(tape, win, [0.0, 0.0, 0.0])
    click(tape, win, [0.0, 30.0, 0.0])
    assert len(win.doc.guides) == 1


def _key(win, kind, key, mods=None, text=""):
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QKeyEvent
    from PySide6.QtWidgets import QApplication
    ev = QKeyEvent({"press": QEvent.KeyPress, "release": QEvent.KeyRelease,
                    "override": QEvent.ShortcutOverride}[kind], key,
                   mods if mods is not None else Qt.NoModifier, text)
    QApplication.sendEvent(win.view, ev)


def test_ctrl_z_does_not_switch_the_tape_to_measure_only(win):  # noqa: F811
    from PySide6.QtCore import Qt
    draw_rect(win)
    win.set_tool("tape")
    tape = win.view.tools["tape"]
    click(tape, win, [40.0, 0.0, 0.0])
    click(tape, win, [40.0, 30.0, 0.0])
    assert tape.make_guides
    # Ctrl+Z as the keyboard sends it: Ctrl down, the shortcut for Z, Ctrl up
    _key(win, "press", Qt.Key_Control, Qt.ControlModifier)
    _key(win, "override", Qt.Key_Z, Qt.ControlModifier, "\x1a")
    win.undo()
    _key(win, "release", Qt.Key_Control)
    assert tape.make_guides, "Ctrl+Z must not switch the Tape Measure to measure only"
    click(tape, win, [0.0, 0.0, 0.0])
    click(tape, win, [0.0, 30.0, 0.0])
    assert len(win.doc.guides) == 1


def test_a_tap_of_ctrl_still_switches_the_tape(win):  # noqa: F811
    from PySide6.QtCore import Qt
    win.set_tool("tape")
    tape = win.view.tools["tape"]
    _key(win, "press", Qt.Key_Control, Qt.ControlModifier)
    assert tape.make_guides, "nothing switches while Ctrl is only held"
    _key(win, "release", Qt.Key_Control)
    assert not tape.make_guides, "a tap of Ctrl switches to measure only"
    _key(win, "press", Qt.Key_Control, Qt.ControlModifier)
    _key(win, "release", Qt.Key_Control)
    assert tape.make_guides
