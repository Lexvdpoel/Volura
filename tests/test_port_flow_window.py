"""The window that shows the air of a port moving, and the picture it draws of it.

``port_flow`` solves a grid and ``port_flow_run`` calibrates the force that drives a port; this
file is about the window on top of them. That a picture is the field of the run on the grid of the
port and nothing more - the walls dark, the air in colour, row 0 of a field at the bottom of it.
That the run works in a thread of its own, so that the window stays alive while the force is found
and while the port moves. That Pause holds the run and Play lets it go, that the window can draw
the vorticity of the air instead of its speed, and that a cabinet whose port cannot be run says so
in words instead of showing an empty picture.

Run with:  python -m pytest tests/test_port_flow_window.py
"""
import os
import sys
import time
from dataclasses import replace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog  # noqa: E402

from volura import port_flow_window as pfw  # noqa: E402
from volura import speaker_box as sb  # noqa: E402
from volura.i18n import tr  # noqa: E402
from volura.speaker_drivers import Driver  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

#: an 8" woofer with the numbers of a datasheet, so that the cabinet below has the port of a real
#: one and not of a driver made up for the test
DRV = Driver(name="Test 8", brand="Tested", size_inch=8.0, fs=73.0, qts=0.33, qes=0.36,
             qms=4.2, vas=14.0, sd=220.0, xmax=5.0, re=5.4, le=0.5, pe=200.0, spl=0.0,
             cutout=187.0, frame=225.0, depth=91.0, bolts=8, bolt_circle=210.0, bolt_d=6.5)


def cabinet(**changes) -> sb.Design:
    """Ten litres tuned to a hundred and forty hertz around that woofer, with a port of sixty
    square centimetres: a port that runs at four metres per second at fifty watt. Its period is a
    hundred and forty nine cells, which is a run a window test can wait for and still finish."""
    asked = dict(box="vented", alignment="manual", vb=10.0, fb=140.0, port_kind="round",
                 port_count=1, port_area=6000.0, power=50.0, thickness=18.0)
    asked.update(changes)
    return sb.Design(DRV, **asked)


def pixels(image) -> np.ndarray:
    """The (row, column, 3) of an image as an array, the rows the way up they are drawn."""
    data = np.frombuffer(image.constBits(), dtype=np.uint8,
                         count=image.height() * image.bytesPerLine())
    data = data.reshape(image.height(), image.bytesPerLine())[:, :image.width() * 3]
    return data.reshape(image.height(), image.width(), 3)


def pump(seconds: float = 0.0, until=None) -> bool:
    """Let the window and its thread work: events go until `until` says enough, or until the
    seconds are up. True when `until` said enough, False when the seconds ran out."""
    end = time.perf_counter() + seconds
    while True:
        QCoreApplication.processEvents()
        if until is not None and until():
            return True
        if time.perf_counter() >= end:
            return False
        time.sleep(0.005)


@pytest.fixture()
def window():
    """A window on the port of a cabinet, closed and gone afterwards however the test ended."""
    parent = QDialog()
    win = pfw.PortFlowDialog(parent, cabinet())
    win.show()
    yield win
    win.reject()
    win.deleteLater()
    parent.deleteLater()
    pump(0.05)


def test_a_picture_is_the_field_of_the_grid_with_the_walls_dark():
    field = np.zeros((9, 20))
    field[1:8, 5:15] = 5.0                        # the air of the bore, at the top of the ramp
    solid = np.zeros((9, 20), dtype=bool)
    solid[[0, 8], :] = True                       # the two walls of the slot
    image = pfw.picture(field, solid, 5.0)
    assert (image.width(), image.height()) == (20, 9)
    shown = pixels(image)
    assert tuple(shown[0, 0]) == tuple(pfw.WALL)          # the walls of the grid are walls
    assert tuple(shown[8, 10]) == tuple(pfw.WALL)
    assert tuple(shown[4, 0]) == tuple(pfw.RAMP[0])       # still air is the first colour
    # row 0 of a field is the bottom of the port and row 0 of an image is the top of it
    assert tuple(shown[7, 10]) == tuple(pfw.RAMP[255])    # field row 1, the bottom of the bore
    assert tuple(shown[1, 10]) == tuple(pfw.RAMP[255])    # field row 7, the top of it


def test_a_window_shows_the_run_of_a_port(window):
    def ready():
        return window.flow is not None and not window.view.pixmap().isNull()

    assert pump(until=ready, seconds=60), "the run was never found"
    flow = window.flow
    assert flow.calibrated                            # and there is something to look at
    assert f"{flow.fb:.0f} Hz" in window.info.text()
    assert f"{flow.peak:.1f} m/s" in window.info.text()
    assert f"{flow.target:.1f} m/s" in window.info.text()
    assert window.table.item(0, 0).text() == flow.shape["label"]
    assert window.table.item(0, 1).text() == f"{flow.target:.1f}"
    assert window.table.item(0, 2).text() == f"{flow.peak:.1f}"
    assert pump(until=lambda: window._rate > 0.0, seconds=20)
    assert window.table.item(0, 3).text() == f"{window._rate:.0f}"


def test_the_window_draws_the_vorticity_when_it_is_asked_for(window):
    assert pump(until=lambda: window.flow is not None, seconds=60), "the run was never found"
    drawn = []
    window.view.show_field = lambda field, _solid, _top: drawn.append(float(np.abs(field).max()))
    assert pump(until=lambda: len(drawn) >= 2, seconds=20)
    slow = max(drawn)
    assert 0.0 < slow < 100.0                        # a port runs at a few metres per second
    window.what.setCurrentIndex(1)
    assert window.what.currentData() == "vorticity"
    assert window._top == 1.0                        # the two fields are not of the same size
    # a frame of the speed may still be on its way when the choice changes, so wait for the
    # frames after it: the air of a port turns a good deal faster than it moves - hundreds of
    # 1/s against a few m/s
    switched = len(drawn)
    assert pump(until=lambda: max(drawn[switched:], default=0.0) > 10.0 * slow, seconds=20), \
        "the vorticity was never drawn"


def test_pause_holds_the_run_and_play_lets_it_go(window):
    assert pump(until=lambda: window.flow is not None, seconds=60), "the run was never found"
    seen = []
    window.thread.frame.connect(seen.append)
    assert pump(until=lambda: len(seen) >= 2, seconds=20)          # the run is going
    window.play.setChecked(False)                                  # Pause
    assert window.play.text() == tr("Play")
    pump(0.5)
    held = len(seen)
    pump(0.5)
    assert len(seen) == held                                       # and it stands still now
    window.play.setChecked(True)
    assert window.play.text() == tr("Pause")
    assert pump(until=lambda: len(seen) > held, seconds=20)


def test_a_port_that_cannot_be_run_says_so_in_the_window():
    quiet = sb.Design(replace(DRV, pe=0.0), box="vented", alignment="manual", vb=10.0,
                      fb=140.0, port_area=6000.0, power=0.0)
    parent = QDialog()
    win = pfw.PortFlowDialog(parent, quiet)
    win.show()
    waiting = win.info.text()
    assert pump(until=lambda: win.info.text() != waiting, seconds=30)
    assert win.flow is None                                        # and no picture of it
    assert not win.play.isEnabled() and not win.what.isEnabled()
    assert win.view.pixmap().isNull()                               # and nothing is drawn of it
    win.reject()
    win.deleteLater()
    parent.deleteLater()
    pump(0.05)