"""The air of a folded horn, watched the way the air of a port is watched.

``horn_flow_run`` cuts the boards of a horn cabinet open along the plane through the middle of
its width and puts that section on the grid of ``port_flow``; this file is about that section and
the short run on it, and about the button on the horn page of "Speaker Cabinet…" that opens the
window on it. Four things are checked.

*The section.* A folded horn of the default design has wood around its path and an open channel
from the chamber of the cone to the mouth: a flood fill from a throat cell reaches a mouth cell
through fluid cells, and the free air in front of the mouth stays free. The grid stays under the
cells ``port_flow`` allows, and ``cell_for`` gives a bigger cell for a bigger cabinet.

*The run.* A short run driven at the corner of the horn moves air and stays finite: no number
that is not a number on the way, and frames in the shape ``port_flow_run`` hands a window.

*The words of the run.* A cell that is no cell is refused, and a horn that gives no throat speed
of its own is driven at the modest one the run has.

*The window.* The button stands on the horn page only for a horn - a folded or a tapped one - and
not for a plain vented box; pressing it opens the window of the air of the horn, and closing it
stops the thread that runs it.

Run with:  python -m pytest tests/test_horn_flow.py
"""
import contextlib
import math
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from volura import horn_flow_run as hfr  # noqa: E402
from volura import port_flow, port_flow_run as pfr, speaker_dialogs, speaker_horn as sh  # noqa: E402
from volura.i18n import tr  # noqa: E402
from volura.settings import qsettings  # noqa: E402
from volura.speaker_drivers import Driver  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

#: an 8" woofer with the numbers of the horn tests, so the cabinet below is a real folded horn
#: and not a driver made up for the test
DRV = Driver(name="Test 8", brand="Tested", size_inch=8.0, fs=45.0, qts=0.5, qes=0.6, qms=4.0,
             vas=12.0, sd=230.0, xmax=3.5, re=6.0, le=0.4, pe=200.0, spl=0.0, cutout=183.0,
             frame=195.0, depth=95.0, bolts=4, bolt_circle=176.0, bolt_d=5.0)

#: the two kinds of horn, as the dialog of part 1 would hand them over
FRONT = sh.resolved(sh.clamp(sh.Design(DRV, horn="front", fc=40.0, size=40.0, power=200.0)))
TAPPED = sh.resolved(sh.clamp(sh.Design(DRV, horn="tapped", fc=40.0, size=40.0, power=200.0)))


def reaches(fluid, seeds, targets) -> bool:
    """True when one of the `seeds` fluid cells reaches one of the `targets` through fluid
    cells, walking the grid four ways at a time."""
    seen = np.zeros(fluid.shape, dtype=bool)
    todo = [tuple(map(int, seed)) for seed in np.argwhere(fluid & seeds)]
    for row, col in todo:
        seen[row, col] = True
    while todo:
        row, col = todo.pop()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            rr, cc = row + dr, col + dc
            if not (0 <= rr < fluid.shape[0] and 0 <= cc < fluid.shape[1]):
                continue
            if not fluid[rr, cc] or seen[rr, cc]:
                continue
            if targets[rr, cc]:
                return True
            seen[rr, cc] = True
            todo.append((rr, cc))
    return False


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
def no_speaker_settings():
    """An empty speaker dialog, whatever a previous test left in the settings."""
    q = qsettings()
    old = {key: q.value(key) for key in q.allKeys() if key.startswith("speaker_")}
    for key in old:
        q.remove(key)
    q.sync()
    yield
    for key in list(q.allKeys()):
        if key.startswith("speaker_"):
            q.remove(key)
    for key, value in old.items():
        q.setValue(key, value)
    q.sync()


@contextlib.contextmanager
def speaker_dialog():
    """A dialog that closes without letting its choices leak into the next test."""
    dlg = speaker_dialogs.SpeakerCabinetDialog(None)
    try:
        yield dlg
    finally:
        dlg._leave = lambda: None
        dlg.reject()
        dlg.deleteLater()


# ------------------------------------------------------------------ the section

@pytest.mark.parametrize("design", (FRONT, TAPPED), ids=("front", "tapped"))
def test_the_section_of_a_folded_horn_has_wood_around_the_path_and_an_open_channel(design):
    """The boards of the cabinet are the walls of the picture and the folds are its air: a
    flood fill from the chamber the cone drives reaches the mouth through fluid cells, and the
    free air in front of the mouth stays free so the air has somewhere to go."""
    cell = hfr.cell_for(design)
    mask, info = hfr.horn_section(design, cell)
    assert mask.shape == info["throat"].shape == info["mouth"].shape
    assert mask.any() and not mask.all()                 # boards around air
    fluid = ~mask
    throat, mouth = info["throat"], info["mouth"]
    assert throat.any() and mouth.any()                  # and both are air themselves
    assert reaches(fluid, throat, mouth)                 # the cone drives to the mouth
    pad = int(info["pad_mm"] // cell) - 1                # the free air in front of the mouth
    assert not mask[:, :pad].any()


@pytest.mark.parametrize("design", (FRONT, TAPPED), ids=("front", "tapped"))
def test_the_grid_stays_under_the_cells_a_run_may_hold(design):
    run = hfr.HornRun(design)
    assert run.grid.nx * run.grid.ny <= port_flow.MAX_CELLS
    assert run.grid.nx * run.grid.ny <= 0.85 * port_flow.MAX_CELLS
    assert run.period >= 1 and math.isfinite(run.period)


def test_cell_for_gives_a_bigger_cell_for_a_bigger_cabinet():
    """The cells come from the cabinet: a horn with a bigger mouth builds a bigger cabinet, and
    the picture of it is drawn on bigger cells."""
    small = sh.resolved(sh.clamp(sh.Design(DRV, horn="front", fc=40.0, size=15.0, power=200.0)))
    big = sh.resolved(sh.clamp(sh.Design(DRV, horn="front", fc=40.0, size=100.0, power=200.0)))
    assert hfr.cell_for(big) > hfr.cell_for(small)


# ------------------------------------------------------------------ the run

def test_a_short_run_moves_air_and_stays_finite():
    """A run driven at the corner of the horn moves the air of its folds and never turns into
    numbers that are not numbers; its frames are the frames a window draws."""
    run = hfr.HornRun(FRONT, cell_mm=6.0)
    assert 0.0 < run.target and run.fb > 0.0
    run.swing(run.target * run.omega)
    run.grid.step(max(1, run.period // 2))
    speed = run.grid.speed_max()
    assert speed > 0.0 and math.isfinite(speed)          # the air moves
    _rho, ux, uy, vorticity = run.grid.fields()          # and stays finite
    assert np.isfinite(ux).all() and np.isfinite(uy).all() and np.isfinite(vorticity).all()
    frames = list(run.frames(every=1, count=3))
    assert all(isinstance(frame, pfr.Frame) for frame in frames)
    assert all(np.isfinite(frame.speed).all() and np.isfinite(frame.vorticity).all()
               for frame in frames)
    assert 0.0 <= frames[-1].phase < 2.0 * math.pi


def test_a_cell_that_is_no_cell_is_refused():
    with pytest.raises(ValueError):
        hfr.horn_section(FRONT, 0.0)
    with pytest.raises(ValueError):
        hfr.horn_section(FRONT, float("nan"))


def test_a_horn_that_gives_no_throat_speed_is_driven_at_a_modest_one(monkeypatch):
    """The speed of the run comes from the throat speed of the design; a design that gives none
    is driven at the modest one the run has, so the window still has a picture."""
    def quiet(driver, design, freqs=None, **kw):
        f = (np.logspace(1.0, 4.0, 60) if freqs is None
             else np.atleast_1d(np.asarray(freqs, dtype=float)))
        return {"throat_ms": [0.0], "freqs": f, "spl": np.zeros(len(f))}

    monkeypatch.setattr(sh, "response", quiet)
    assert hfr.horn_shape(FRONT)["velocity"] == hfr.DEFAULT_THROAT_MS
    assert hfr.horn_shape(FRONT)["fb"] > 0.0


# ------------------------------------------------------------------ the window

def test_the_horn_flow_button_is_only_for_a_horn(no_speaker_settings):
    """The air of a horn is only worth watching where there is a horn. Both kinds of horn get
    the button; a plain vented box keeps it closed."""
    with speaker_dialog() as dlg:
        dlg.fill_drivers("18DS115")
        dlg.box.setCurrentIndex(dlg.box.findData("front_horn"))
        dlg._recompute()
        assert dlg.b_horn_flow.isEnabled()
        dlg.box.setCurrentIndex(dlg.box.findData("tapped_horn"))
        dlg._recompute()
        assert dlg.b_horn_flow.isEnabled()
        dlg.box.setCurrentIndex(dlg.box.findData("vented"))
        dlg._recompute()
        assert not dlg.b_horn_flow.isEnabled()


def test_the_horn_flow_button_opens_a_window_with_the_air_of_the_horn(no_speaker_settings):
    """The window is modeless: the dialog that opened it stays open and alive while the horn is
    worked out. Closing the window stops the thread that runs it."""
    with speaker_dialog() as dlg:
        dlg.fill_drivers("18DS115")
        dlg.box.setCurrentIndex(dlg.box.findData("front_horn"))
        dlg._recompute()
        dlg.b_horn_flow.click()
        window = dlg._horn_flow
        try:
            assert window is not None and window.isVisible() and not window.isModal()
            assert window.design is dlg.design()
            assert window.windowTitle() == tr("The air in the horn")
        finally:
            window.reject()
        pump(0.2)
        assert not window.thread.isRunning()