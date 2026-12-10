"""The air of a port, seen moving: the window the Port tab of "Speaker Cabinet…" opens on it.

``port_flow_run`` builds the grid of a port and finds the force that drives it, and says nothing
about a picture or a window. This is that: the run of a port in a thread of its own - calibrating
the force takes a few seconds of solver, and neither that nor a picture of it may stop the dialog
that opened it - and the window that draws what the run hands on, with the speed of the air and
the vorticity of it to choose between, Play and Pause, and the numbers of the port beside it.

What is seen is a slot. The solver works on two parallel walls the diameter of the port apart,
which is the plane through its axis, so the picture is the air along that plane and not the round
of a tube: the box on the left, the bore through the middle and the room on the right, with the
walls of the grid dark and the air in colour from the blue of still air to the red of a port at
its peak. The colours are scaled to the largest value the window has seen and let go of it
slowly, so that a swinging port keeps its colours from one picture to the next.

No solver work happens in the thread of the window: everything a run does is in
``port_flow_run``, and this module only carries it, draws it and keeps it out of the way.
"""
from __future__ import annotations

import threading
import time

import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QHBoxLayout, QHeaderView,
                               QLabel, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout)

from . import horn_flow_run as hfr
from . import port_flow_run as pfr
from .i18n import tr

#: how many pictures of one period the window asks the run for: enough for a swing that does not
#: jump from one picture to the next, and few enough that the solver is not asked for more of the
#: run than the screen can draw
FRAMES_PER_PERIOD = 24
#: the ms a paused run lets pass before it looks again, so that a window that is paused does not
#: spin a thread
PAUSE_MS = 50
#: how much of the largest value a picture has seen is let go of with every new one
DECAY = 0.99
#: the colours of a picture, at the value of a picture as a fraction of the largest one seen:
#: still air is the blue of the night, and the faster the air the further the colour goes through
#: the cyan and the yellow to the red of a port at its peak
STOPS = ((0.00, (12, 24, 64)), (0.40, (24, 120, 190)), (0.70, (240, 220, 90)),
         (1.00, (220, 40, 30)))
#: the colour of a cell of the grid that is wall and not air
WALL = (26, 26, 30)


def _ramp() -> np.ndarray:
    """(256, 3) uint8, the colour of every step of :data:`STOPS`, one row per step of a picture."""
    at = np.array([stop for stop, _colour in STOPS], dtype=float)
    stops = np.array([colour for _stop, colour in STOPS], dtype=float)
    steps = np.linspace(0.0, 1.0, 256)
    table = np.stack([np.interp(steps, at, stops[:, c]) for c in range(3)], axis=1)
    return np.rint(table).astype(np.uint8)


#: the colours of a picture, ready to be looked up
RAMP = _ramp()


class _Stopped(Exception):
    """Raised inside a run that was asked to stop, so that a closed window does not wait for the
    period the run happens to be in."""


def picture(field, solid, top: float) -> QImage:
    """One picture of a run as an image: `field` what the colours are of, `solid` the cells of the
    grid that are wall, and `top` the value the colours are scaled to.

    Row 0 of a field is the bottom of the port and row 0 of an image is the top of it, so the
    picture is turned over on the way.
    """
    value = np.clip(np.abs(field) / max(float(top), 1e-12), 0.0, 1.0)[::-1]
    rgb = RAMP[np.rint(value * 255.0).astype(np.uint8)]
    rgb[solid[::-1]] = WALL
    rows, cols = rgb.shape[0], rgb.shape[1]
    line = (cols * 3 + 3) // 4 * 4                   # an image wants every row on four bytes
    data = np.zeros((rows, line), dtype=np.uint8)
    data[:, :cols * 3] = rgb.reshape(rows, cols * 3)
    return QImage(data, cols, rows, line, QImage.Format_RGB888).copy()


class PortView(QLabel):
    """The picture of a port: one cell of the grid, the walls dark and the air in colour, drawn
    as large as the window lets it be."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(520, 260)
        self._field = None
        self._solid = None
        self._top = 1.0

    def show_field(self, field, solid, top: float):
        """Draw one picture of a run: `field` what the colours are of, `solid` the walls of the
        grid and `top` the value they are scaled to."""
        self._field, self._solid, self._top = field, solid, top
        self._draw()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._draw()

    def _draw(self):
        if self._field is None:
            return
        image = picture(self._field, self._solid, self._top)
        size = self.size()
        if size.width() > 16 and size.height() > 16:
            image = image.scaled(size.width() - 8, size.height() - 8, Qt.KeepAspectRatio,
                                 Qt.SmoothTransformation)
        self.setPixmap(QPixmap.fromImage(image))


class PortFlowThread(QThread):
    """The run of a port in a thread of its own.

    It builds the run, works it through the periods it needs to find the force of the swing and
    hands that run on, and then steps it and hands on a picture every
    ``1 / FRAMES_PER_PERIOD`` of a period - until the window is paused, or closed.

    `factory` is the class of the run: ``port_flow_run.PortRun`` for the air of a port and
    ``horn_flow_run.HornRun`` for the air of a horn, so the same thread carries both.

    Nothing here may touch a widget: the pictures travel to the window by signal, and the run is
    only read there for the numbers beside the picture.
    """

    ready = Signal(object)
    frame = Signal(object)
    progress = Signal(float, str)
    failed = Signal(str)

    def __init__(self, design, parent=None, factory=None):
        super().__init__(parent)
        self.design = design
        self.factory = factory if factory is not None else pfr.PortRun
        self._pause = threading.Event()
        self._pause.set()                            # a run starts out going

    # ---- what the window asks of it
    def pause(self):
        self._pause.clear()

    def resume(self):
        self._pause.set()

    def _report(self, fraction: float, text: str):
        """Where the calibration is: told to the window, and the way a closed window says stop."""
        self.progress.emit(fraction, text)
        if self.isInterruptionRequested():
            raise _Stopped()

    # ---- the thread itself
    def run(self):
        try:
            flow = self.factory(self.design)
            flow.calibrate(report=self._report)
        except _Stopped:
            return                                   # the window went away while it worked
        except (ValueError, RuntimeError) as e:      # what the cabinet asks cannot be run
            self.failed.emit(str(e))
            return
        self.ready.emit(flow)
        chunk = max(1, flow.period // FRAMES_PER_PERIOD)
        for frame in flow.frames(every=chunk):
            if self.isInterruptionRequested():
                return
            while not self._pause.is_set():
                if self.isInterruptionRequested():
                    return
                self.msleep(PAUSE_MS)
            self.frame.emit(frame)


class PortFlowDialog(QDialog):
    """The air of the port of a cabinet, moving.

    Opened from the Port tab of "Speaker Cabinet…" for a box that has a port, it shows the grid of
    that port with the air of it swinging at the tuning of the box and at the speed the port runs
    at the power of the design. The picture is the speed of the air or the vorticity of it, `Play`
    and `Pause` hold the run and let it go, and the row of numbers under it says what the port is,
    the speed it was driven to, the speed it reached and how many steps a second the run makes -
    the last of those because a picture of a port is a solver, and a solver is worth knowing the
    pace of.

    The run works in a thread of its own (see :class:`PortFlowThread`): calibrating the force takes
    seconds and drawing a picture takes more, and the dialog that opened this stays open and alive
    while both happen.
    """

    def __init__(self, win, design, factory=None):
        super().__init__(win)
        self.win = win
        self.design = design
        self.factory = factory if factory is not None else pfr.PortRun
        self.flow = None                    # the run, once the thread has calibrated it
        self.table = None                   # the row of numbers under the picture
        self._chunk = 1                     # the steps of the run between two pictures
        self._top = 1.0                     # the largest value the colours have been scaled to
        self._steps = 0                     # the steps of the run since the pace was read
        self._clock = time.perf_counter()
        self._rate = 0.0                    # steps per second
        self.setWindowTitle(tr("The air in the port"))
        self.resize(780, 600)
        lay = QVBoxLayout(self)
        self.view = PortView()
        self.view.setToolTip(tr("The air along the plane through the axis of the port: the box on "
                                "the left, the bore through the middle and the room on the right, "
                                "with the walls of the grid dark and the air in colour"))
        lay.addWidget(self.view, 1)
        self.note = QLabel(tr('The air swings in and out of the port at the tuning of the box. Where it is brightest at the ends of the port it lets go of the wall, and that is where a port starts to chuff; rounded ends make those spots smaller. The picture is a flat slot through the axis of the port: a round port has more wall around its air, so the real friction is a little higher.'))
        self.note.setWordWrap(True)
        lay.addWidget(self.note)
        controls = QHBoxLayout()
        self.play = QPushButton(tr("Pause"))
        self.play.setCheckable(True)
        self.play.setChecked(True)
        self.play.setToolTip(tr("Hold the run and let it go again"))
        self.what = QComboBox()
        self.what.addItem(tr("Speed of the air"), "speed")
        self.what.addItem(tr("Vorticity of the air"), "vorticity")
        self.what.setToolTip(tr("What the colours of the picture are of: how fast the air moves, "
                                "or how much it turns - the turning is what the flare of a port "
                                "takes away"))
        self.info = QLabel(tr("Working out the air in the port…"))
        self.info.setWordWrap(True)
        for widget in (self.play, self.what):
            controls.addWidget(widget)
        controls.addWidget(self.info, 1)
        lay.addLayout(controls)
        lay.addWidget(self._table())
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        box = QDialogButtonBox()
        box.addButton(tr("Close"), QDialogButtonBox.RejectRole)
        box.rejected.connect(self.reject)
        buttons.addWidget(box)
        lay.addLayout(buttons)
        self.play.toggled.connect(self._play_toggled)
        self.what.currentIndexChanged.connect(self._what_changed)
        self.thread = PortFlowThread(design, self, self.factory)
        self.thread.ready.connect(self._ready)
        self.thread.frame.connect(self._frame)
        self.thread.progress.connect(self._progress)
        self.thread.failed.connect(self._failed)
        self.thread.start()

    def _table(self) -> QTableWidget:
        """The row of numbers under the picture: what the port is, the speed it was driven to, the
        speed it reached and the pace the run makes."""
        table = QTableWidget(1, 4)
        table.setHorizontalHeaderLabels([tr("Port"), tr("Target peak (m/s)"),
                                         tr("Reached peak (m/s)"), tr("Steps per second")])
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QTableWidget.NoEditTriggers)
        table.setSelectionBehavior(QTableWidget.SelectRows)
        table.setAccessibleName(tr("The port"))
        table.setMaximumHeight(76)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table = table
        self._fill_table()
        return table

    def _fill_table(self):
        """The numbers of the run in the table, as far as they are known."""
        flow = self.flow
        if flow is None:
            cells = (tr("Working out…"), "…", "…", "…")
        else:
            cells = (flow.shape.get("label") or tr("Port"), f"{flow.target:.1f}",
                     f"{flow.peak:.1f}", f"{self._rate:.0f}" if self._rate else "…")
        for column, text in enumerate(cells):
            item = QTableWidgetItem(text)
            if column:
                item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.table.setItem(0, column, item)

    # ---- what the thread says
    def _progress(self, _fraction: float, text: str):
        self.info.setText(text)

    def _ready(self, flow):
        """The run, once its force is found: the numbers beside the picture are of it now."""
        self.flow = flow
        self._chunk = max(1, flow.period // FRAMES_PER_PERIOD)
        self._top = 1.0
        self._steps, self._clock = 0, time.perf_counter()
        self.info.setText(self._numbers())
        self._fill_table()

    def _frame(self, frame):
        """One picture of the run: drawn, and the pace of the run read from it."""
        if self.flow is None:
            return
        now = time.perf_counter()
        self._steps += self._chunk
        if now - self._clock >= 0.5:
            self._rate = self._steps / (now - self._clock)
            self._steps, self._clock = 0, now
            self._fill_table()
        field = (np.abs(frame.vorticity) if self.what.currentData() == "vorticity"
                 else frame.speed)
        self._top = max(float(field.max()), self._top * DECAY)
        self.view.show_field(field, self.flow.grid.solid, self._top)
        self.info.setText(self._numbers(frame))

    def _numbers(self, frame=None) -> str:
        """The line under the picture: when the run is, at what frequency, and what speed the port
        moves at against the speed it was driven to."""
        flow = self.flow
        if flow is None:
            return tr("Working out the air in the port…")
        return tr("{time:.0f} ms at {fb:.0f} Hz, {peak:.1f} m/s peak, {target:.1f} m/s at the "
                  "design's maximum SPL").format(time=frame.time_ms if frame else 0.0,
                                                 fb=flow.fb, peak=flow.peak, target=flow.target)

    def _failed(self, text: str):
        """What the cabinet asked for cannot be run: the window says so and has no picture."""
        self.flow = None
        self.info.setText(self._fail_message(text))
        self.play.setEnabled(False)
        self.what.setEnabled(False)
        self._fill_table()

    def _fail_message(self, text: str) -> str:
        """The words the window uses when the run could not be built; a horn says *horn*."""
        return tr("The air of this port could not be run: {error}").format(error=text)

    # ---- what the hand asks
    def _play_toggled(self, going: bool):
        if going:
            self.thread.resume()
            self.play.setText(tr("Pause"))
        else:
            self.thread.pause()
            self.play.setText(tr("Play"))

    def _what_changed(self, _index):
        self._top = 1.0                       # the two fields are not of the same size

    def done(self, result):
        """Stop the run before the window goes: a thread that outlives its window would go on
        stepping a grid nobody looks at."""
        thread = getattr(self, "thread", None)
        if thread is not None:
            thread.resume()                   # a paused run must still be able to finish
            thread.requestInterruption()
            thread.wait()
        super().done(result)


class HornFlowDialog(PortFlowDialog):
    """The air of a folded horn, moving.

    Opened from the Horn tab of "Speaker Cabinet…" for a folded or tapped horn, it is the window
    of the port on the run of ``horn_flow_run``: the side section of the cabinet of the design -
    its boards, its folds, its chamber - with the air of it swinging at the corner the horn plays
    down to and at the speed the throat really runs at the power of the design, the free air in
    front of the mouth open so the air can leave. The picture is the speed of the air or the
    vorticity of it, Play and Pause hold the run and let it go, and the row of numbers under it
    says what the horn is, the speed it was driven to, the speed it reached and how many steps a
    second the run makes.

    The run works in a thread of its own, exactly as the window of the port does: calibrating the
    force takes seconds and drawing a picture takes more, and the dialog that opened this stays
    open and alive while both happen.
    """

    def __init__(self, win, design):
        super().__init__(win, design, factory=hfr.HornRun)
        self.setWindowTitle(tr("The air in the horn"))
        self.view.setToolTip(tr("The air through the folds of the horn: the room in front of the "
                                "mouth on the left, the boards of the cabinet dark and the air of "
                                "the path in colour, from the chamber of the cone to the mouth"))
        self.note.setText(tr("The cone drives the air at the corner the horn plays down to and "
                             "the air runs the folds to the mouth. Where it is brightest at a "
                             "turn or at the mouth the air speeds up and lets go of the board, "
                             "and that is where a horn gets noisy; a fold that shows more colour "
                             "than its neighbour carries more of the air. The picture is the side "
                             "section through the middle of the width of the cabinet: the boards "
                             "as the boards they are, and the room in front of the mouth on the "
                             "left."))
        self.info.setText(tr("Working out the air in the horn…"))
        self.table.setHorizontalHeaderLabels([tr("Horn"), tr("Target peak (m/s)"),
                                             tr("Reached peak (m/s)"), tr("Steps per second")])
        self.table.setAccessibleName(tr("The horn"))

    def _fail_message(self, text: str) -> str:
        return tr("The air of this horn could not be run: {error}").format(error=text)