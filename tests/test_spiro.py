"""Spirograph patterns: rosettes from rolling circles and guilloché rings, for the laser.

`volura.spiro` draws the patterns as data: a hypotrochoid or an epitrochoid of whole
numbers of teeth, a rosette of a few turned copies of it, and the wavy rings of a
guilloché, all as closed polylines in millimetres around the origin. The window puts
them on the engrave layer in one undo step.

These tests (Qt offscreen) measure the curves (that they close, how many lobes they have,
that the chord error stays under its tolerance), the refusals (a wheel as big as its ring,
no teeth, a pattern with too many loops, rings that do not fit) and the place in the
interface (the Laser and Mill menu next to the material test, the dialog that remembers
its settings, the layers in one undo step).

Run with:  python -m pytest tests/test_spiro.py
"""
import math
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QMenu  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import spiro  # noqa: E402
from volura.sheet_dialogs import SpiroDialog  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

DIAMETER = 120.0
OPTIONS = {"kind": "hypo", "R": 96, "r": 36, "pen_pct": 60.0, "copies": 1, "waves": 24,
           "amplitude": 3.0, "rings": 8, "spacing": 1.5, "phase": 0.5, "diameter": DIAMETER}


def loops(**over):
    """The polylines of the dialog options of `OPTIONS`, with `over` on top."""
    from volura.sheet_dialogs import spiro_pattern
    o = dict(OPTIONS)
    o.update(over)
    return spiro_pattern(o)


def curve_error(pts, R, r, d, inside=True, finer=20, stride=1):
    """The largest distance of the true curve - sampled `finer` times as densely as
    `pts`, and every `stride`th of those - to the polyline of `pts`: what the tolerance
    of a sampler is about. A stride keeps the check of a long curve quick."""
    at = spiro._curve(int(R), int(r), float(d), inside)
    turns = int(r) // math.gcd(int(R), int(r))
    span = 2.0 * math.pi * turns
    fine = at(np.linspace(0.0, span, finer * len(pts), endpoint=False))[::stride]
    a = pts[None, :, :]
    seg = (np.vstack([pts[1:], pts[:1]]) - pts)[None, :, :]
    length = np.einsum("kij,kij->ki", seg, seg)
    worst = 0.0
    for i in range(0, len(fine), 200):
        chunk = fine[i:i + 200]
        u = np.einsum("kij,kij->ki", chunk[:, None, :] - a, seg) \
            / np.where(length > 0.0, length, 1.0)
        off = chunk[:, None, :] - (a + np.clip(u, 0.0, 1.0)[:, :, None] * seg)
        worst = max(worst, float(np.sqrt((off ** 2).sum(axis=2)).min(axis=1).max()))
    return worst


def radius(pts) -> np.ndarray:
    """The distance of every point of `pts` from the origin."""
    q = np.asarray(pts, dtype=float)
    return np.hypot(q[:, 0], q[:, 1])


def ink(widget) -> int:
    """How many pixels of a widget are not white: what its paintEvent drew."""
    img = widget.grab().toImage().convertToFormat(QImage.Format_ARGB32)
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    return int(np.count_nonzero(a[:, :, :3].min(axis=2) < 200))


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()            # handle the deferred initial view now
    w.resize(900, 600)
    w.settings.spiro_kind = "hypo"
    w.settings.spiro_fixed = 96
    w.settings.spiro_rolling = 36
    w.settings.spiro_pen = 60.0
    w.settings.spiro_copies = 1
    w.settings.spiro_waves = 24
    w.settings.spiro_amplitude = 3.0
    w.settings.spiro_rings = 8
    w.settings.spiro_spacing = 1.5
    w.settings.spiro_phase = 0.5
    w.settings.spiro_diameter = DIAMETER
    yield w
    w.doc.dirty = False
    w.close()


def clean(text):
    return text.replace("&", "").replace("…", "").replace("...", "").strip()


def menu_labels(win, title):
    for m in win.menuBar().findChildren(QMenu):
        if clean(m.title()) == title:
            return [clean(a.text()) for a in m.actions() if not a.isSeparator()]
    raise AssertionError(f"no menu {title}")


# ------------------------------------------------------------------ the trochoid

def test_a_hypotrochoid_closes_after_r_over_gcd_turns_and_has_its_lobes():
    pts = spiro.trochoid(96, 36, 24)                  # gcd 12: 3 turns, 8 lobes
    assert len(pts) > 100
    r = radius(pts)
    assert r.max() == pytest.approx(96 - 36 + 24)     # the pen at its furthest
    tops = (r > np.roll(r, 1)) & (r > np.roll(r, -1))
    assert int(tops.sum()) == 96 // math.gcd(96, 36) == 8
    # it is closed: the last point is one short chord from the first, and the loop closes
    # on itself instead of jumping back over the pattern
    step = np.vstack([pts[1:], pts[:1]]) - pts
    chord = np.hypot(step[:, 0], step[:, 1])
    assert 0.0 < chord[-1] < 0.05 * chord.sum(), "the loop closes on itself"
    assert not np.allclose(pts[0], pts[-1]), "the first point is not repeated"


def test_the_chord_error_stays_under_the_tolerance():
    for R, r, d, inside in ((96, 36, 24, True), (60, 20, 20, False), (100, 7, 40, True)):
        pts = spiro.trochoid(R, r, d, inside=inside)
        assert curve_error(pts, R, r, d, inside, stride=max(1, len(pts) // 200)) \
            < spiro.CHORD_ERROR, (R, r, d, inside)


def test_a_pen_on_the_wheel_touches_the_ring_and_no_pen_makes_a_circle():
    assert radius(spiro.trochoid(96, 36, 36)).max() == pytest.approx(96.0, abs=0.05)
    ring = spiro.trochoid(96, 36, 0)
    assert radius(ring).max() == pytest.approx(96 - 36)
    assert radius(ring).min() == pytest.approx(96 - 36, abs=0.05)


def test_an_epitrochoid_reaches_ring_plus_wheel_plus_pen():
    pts = spiro.trochoid(60, 20, 20, inside=False)
    assert radius(pts).max() == pytest.approx(60 + 20 + 20)
    assert int(((radius(pts) > np.roll(radius(pts), 1))
                & (radius(pts) > np.roll(radius(pts), -1))).sum()) == 60 // math.gcd(60, 20)


def test_scale_to_puts_the_pattern_on_its_diameter():
    pts = spiro.trochoid(96, 36, 24)
    for diameter in (10.0, 120.0, 600.0):
        assert radius(spiro.scale_to(pts, diameter)).max() == pytest.approx(diameter / 2.0)


def test_three_copies_of_a_rosette_are_turned_into_each_other():
    copies = spiro.rosette(96, 36, 24, DIAMETER, copies=3)
    assert len(copies) == 3
    assert all(radius(q).max() == pytest.approx(DIAMETER / 2.0) for q in copies)
    lengths = [spiro.path_length(q) for q in copies]
    assert lengths[0] == pytest.approx(lengths[1]) == pytest.approx(lengths[2])
    # the second copy is the first turned over 360 / (3 x 8) = 15 degrees
    a = math.radians(360.0 / (3 * 8))
    turn = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    assert np.allclose(copies[1], copies[0] @ turn.T, atol=1e-9)


# ------------------------------------------------------------------ the guilloche

def test_guilloche_rings_wave_between_their_base_and_the_wave():
    rings = spiro.guilloche(100.0, waves=24, amplitude=3.0, rings=8, spacing=1.5, phase=0.5)
    assert len(rings) == 8
    for k, ring in enumerate(rings):
        base = 100.0 / 2.0 - 3.0 - k * 1.5
        r = radius(ring)
        assert r.max() <= base + 3.0 + 1e-9 and r.min() >= base - 3.0 - 1e-9
        assert r.max() > base + 2.5 and r.min() < base - 2.5, "the ring really waves"


def test_guilloche_rings_that_do_not_fit_are_a_clear_text():
    spiro.guilloche(100.0, rings=8, spacing=1.5)                # fits
    with pytest.raises(ValueError) as e:
        spiro.guilloche(20.0, rings=8, spacing=1.5)             # the innermost is too small
    assert "ring" in str(e.value)
    spiro.guilloche(20.0, rings=1, spacing=1.5)                 # one ring fits
    with pytest.raises(ValueError):
        spiro.guilloche(0.0)


def test_pattern_dispatches_by_name():
    assert len(spiro.pattern("hypo", R=96, r=36, d=24.0, diameter=100.0, copies=2)) == 2
    assert len(spiro.pattern("epi", R=60, r=20, d=20.0, diameter=100.0)) == 1
    assert len(spiro.pattern("guilloche", diameter=100.0, rings=5)) == 5
    with pytest.raises(ValueError):
        spiro.pattern("squiggles")


# ------------------------------------------------------------------ the refusals

def test_a_wheel_that_does_not_fit_its_ring_is_a_clear_text():
    with pytest.raises(ValueError):
        spiro.trochoid(36, 36, 10)                       # as big as the ring
    with pytest.raises(ValueError):
        spiro.trochoid(36, 48, 10)                       # bigger than the ring
    with pytest.raises(ValueError):
        spiro.trochoid(36, 0, 10)                        # no teeth
    with pytest.raises(ValueError):
        spiro.trochoid(0, 12, 10)                        # no ring
    with pytest.raises(ValueError):
        spiro.trochoid(96, 36, -1.0)                     # a pen behind the wheel
    with pytest.raises(ValueError):
        spiro.scale_to(spiro.trochoid(96, 36, 24), 0.0)  # a pattern of no width


def test_a_pattern_with_too_many_loops_is_refused():
    with pytest.raises(ValueError) as e:
        spiro.trochoid(199, 198, 198.0, inside=False, tol=0.001)   # 198 turns, a fine one
    assert "loops" in str(e.value)


def test_the_small_edges_of_the_generators():
    assert len(spiro.rosette(96, 36, 24, 100.0, copies=0)) == 1, "no copy is one copy"
    assert len(spiro.rosette(60, 20, 20, 100.0, inside=False, copies=2)) == 2
    one = spiro.guilloche(50.0, waves=1, amplitude=5.0, rings=1, spacing=1.0, phase=0.0)
    assert len(one) == 1 and radius(one[0]).max() == pytest.approx(25.0)
    assert spiro.path_length(np.array([[0.0, 0.0]])) == 0.0
    assert len(spiro.scale_to(np.array([]), 100.0)) == 0, "nothing to scale"
    with pytest.raises(ValueError):
        spiro.trochoid(96, 36, 24, tol=0.0)               # a tolerance of nothing
    with pytest.raises(ValueError):
        spiro.rosette(36, 48, 10.0, 100.0)                # the wheel does not fit


# ------------------------------------------------------------------ in the window

def test_the_spirograph_follows_the_material_test_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Spirograph Pattern") == labels.index("Material Test") + 1


def test_the_command_puts_the_pattern_on_the_engrave_layer_in_one_undo_step(win):
    made = loops()
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.make_spiro(OPTIONS)
    assert added and len(added) == len(made)
    assert len(win.doc.undo_stack) == steps + 1, "the pattern is not one undo step"
    engrave = win.doc.sheet.default_layer("engrave")
    assert all(p.layer == engrave and p.closed for p in added)
    assert all(p in win.sheet_view.selected_paths() for p in added)
    assert "1 line" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before


def test_the_pattern_takes_the_free_place_beside_what_is_there(win):
    sheet = win.doc.sheet
    sheet.add_path([[0.0, 0.0], [40.0, 0.0], [40.0, 30.0], [0.0, 30.0]], closed=True,
                   layer=sheet.default_layer("cut"), src=1)
    gap = float(sheet.sheet_gap or 0.0)
    added = win.make_spiro(OPTIONS)
    pts = np.vstack([np.asarray(p.pts, dtype=float) for p in added])
    centre = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
    assert centre[0] == pytest.approx(40.0 + gap + DIAMETER / 2.0)
    assert centre[1] == pytest.approx(DIAMETER / 2.0), "it stands on the same line"
    sheet.sheet_w, sheet.sheet_h = 300.0, 200.0
    sheet.paths = []
    added = win.make_spiro(OPTIONS)
    pts = np.vstack([np.asarray(p.pts, dtype=float) for p in added])
    assert 0.5 * (pts.min(axis=0) + pts.max(axis=0)) == pytest.approx([150.0, 100.0]), \
        "on an empty worksheet it sits in the middle of the sheet"
    sheet.sheet_w = sheet.sheet_h = None
    sheet.paths = []
    added = win.make_spiro(OPTIONS)
    pts = np.vstack([np.asarray(p.pts, dtype=float) for p in added])
    assert pts.min(axis=0) == pytest.approx([0.0, 0.0]), "without a sheet it starts in the corner"


def test_a_pattern_that_cannot_be_made_is_a_clear_text(win):
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    assert win.make_spiro({**OPTIONS, "R": 36, "r": 48}) is None
    assert win.doc.sheet.paths == before, "nothing is added when the pattern fails"
    assert len(win.doc.undo_stack) == steps
    assert win.hint.text()


def test_an_accepted_dialog_puts_the_pattern_on_the_worksheet(win, monkeypatch):
    def fill(dlg):
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    made = loops()
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.spiro_dialog()
    assert added and len(added) == len(made)
    assert len(win.doc.undo_stack) == steps + 1
    win.doc.undo()
    assert win.doc.sheet.paths == before


def test_five_rings_of_a_guilloche_give_five_paths(win, monkeypatch):
    def fill(dlg):
        dlg.kind.setCurrentIndex(2)
        dlg.rings.setValue(5)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    added = win.spiro_dialog()
    assert added is not None and len(added) == 5
    assert all(p.layer == win.doc.sheet.default_layer("engrave") for p in added)


def test_the_dialog_starts_at_the_last_values_and_remembers_the_new_ones(win, monkeypatch):
    seen = []

    def fill(dlg):
        seen.append((dlg.kind.currentData(), dlg.R.value(), dlg.r.value(), dlg.pen.value(),
                     dlg.copies.value(), dlg.diameter.value()))
        if len(seen) == 1:
            dlg.kind.setCurrentIndex(1)              # around a wheel
            dlg.R.setValue(60)
            dlg.r.setValue(20)
            dlg.pen.setValue(100.0)
            dlg.copies.setValue(3)
            dlg.diameter.setValue(180.0)
            return QDialog.Accepted
        return QDialog.Rejected

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.spiro_dialog()
    assert seen[0] == ("hypo", 96, 36, 60.0, 1, DIAMETER)
    assert (win.settings.spiro_kind, win.settings.spiro_fixed, win.settings.spiro_rolling,
            win.settings.spiro_copies) == ("epi", 60, 20, 3)
    s = app_module.Settings()
    assert (s.spiro_kind, s.spiro_diameter, s.spiro_pen) == ("epi", 180.0, 100.0)
    win.spiro_dialog()
    assert seen[1] == ("epi", 60, 20, 100.0, 3, 180.0), \
        "the next dialog starts where the last one left off"


def test_the_preview_draws_the_pattern_and_says_what_it_is(win):
    dlg = SpiroDialog(win)
    assert dlg.preview.width() == dlg.preview.height(), "the preview is square"
    assert "1 line" in dlg.note.text() and "m of line" in dlg.note.text()
    QCoreApplication.processEvents()
    assert ink(dlg.preview) > 100, "the preview drew nothing"
    dlg.kind.setCurrentIndex(2)                       # guilloché: 8 rings
    QCoreApplication.processEvents()
    assert "8 lines" in dlg.note.text()
    assert ink(dlg.preview) > 100
    dlg.R.setValue(36)                                # and a wheel as big as its ring
    dlg.kind.setCurrentIndex(0)
    dlg.r.setValue(96)
    QCoreApplication.processEvents()
    assert dlg.preview.lines == [] and dlg.note.text(), "the refusal is in the line under it"
    dlg.close()


def test_the_preview_says_so_when_there_is_nothing_to_draw(win):
    dlg = SpiroDialog(win)
    dlg.preview.set_pattern(None)
    QCoreApplication.processEvents()
    assert ink(dlg.preview) > 0, "it still says that there is nothing"
    dlg.preview.set_pattern([np.array([[0.0, 0.0], [1.0, 0.0]])])     # a hair of a line
    QCoreApplication.processEvents()
    dlg.close()