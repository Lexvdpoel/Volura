"""Sundials: a horizontal garden dial for the laser, in a plate and a gnomon.

`volura.sundial` draws a horizontal sundial: a round or square plate with the hour lines
engraved for the latitude - tan θ = sin φ × tan H - the hour numbers, the latitude mark,
two slots for the joint and a triangular gnomon whose style rises at the latitude angle
and slots upright into the plate. These tests measure the hour angles, the gnomon and its
foot in 3D, the hour lines and the joint, what the sundial refuses, and the command end
to end: the dialog, the parts on the worksheet in one undo step and the settings that come
back.

Run with:  python -m pytest tests/test_sundial.py
"""
import math
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import manifold3d as mf  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QMenu  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import boxgen, sundial  # noqa: E402
from volura.sheet_dialogs import SundialDialog  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

LAT = sundial.LATITUDE_DEFAULT
LON = sundial.LON_OFFSET_DEFAULT
SIZE = sundial.SIZE_DEFAULT
T = sundial.T_DEFAULT
FIRST = sundial.FIRST_DEFAULT
LAST = sundial.LAST_DEFAULT
FIT = sundial.FIT_DEFAULT


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()            # handle the deferred initial view now
    w.resize(900, 600)
    w.settings.sundial_latitude = LAT
    w.settings.sundial_longitude = LON
    w.settings.sundial_shape = "round"
    w.settings.sundial_size = SIZE
    w.settings.sundial_t = T
    w.settings.sundial_first = FIRST
    w.settings.sundial_last = LAST
    w.settings.sundial_roman = False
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


def dial(**kw):
    """The default sundial, unless a test says otherwise."""
    return sundial.sundial(**kw)


def of_kind(made, kind):
    """The panels of one kind."""
    return [p for p in made["panels"] if str(p.name) == kind]


def placed(panel):
    """The contour of a panel in the world of the 3D model."""
    return np.asarray(panel.placed(), dtype=float)


def shoelace(loop):
    """The signed area of a closed loop, positive counter-clockwise."""
    q = np.asarray(loop, dtype=float)
    x, y = q[:, 0], q[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def on_plate(made):
    """The engraving of the dial in the plate's own place, centred on the dial centre."""
    shift = (np.asarray(made["parts"][0]["loop"], dtype=float)[0]
             - np.asarray(made["panels"][0].points, dtype=float)[0])
    return [np.asarray(q, dtype=float) - shift for q in made["engrave"]]


def start_of(line):
    """The middle of the inner edge of an hour line: where it starts on the ray."""
    q = np.asarray(line, dtype=float)
    return 0.5 * (q[0] + q[1])


# ------------------------------------------------------------------ the formula

def test_the_hour_angle_is_the_formula_at_the_pole_and_at_fifty_two():
    # at the pole every hour line stands at its own hour angle
    assert sundial._hour_angle(90.0, 15) == pytest.approx(45.0)
    assert sundial._hour_angle(90.0, 9) == pytest.approx(-45.0)
    assert sundial._hour_angle(90.0, 13) == pytest.approx(15.0)
    # at 52 the 15:00 line stands at atan(sin 52° × tan 45°) ≈ 38.24° from noon
    assert sundial._hour_angle(52.0, 15) == pytest.approx(
        math.degrees(math.atan(math.sin(math.radians(52.0)) * math.tan(math.radians(45.0)))),
        abs=1e-9)
    assert sundial._hour_angle(52.0, 15) == pytest.approx(38.24, abs=0.01)
    # the morning and the afternoon lines are mirror images of each other
    for k in (1, 2, 3, 4, 5, 6):
        assert sundial._hour_angle(52.0, 12 - k) == pytest.approx(-sundial._hour_angle(52.0, 12 + k))
    # and the six o'clock line stands due west, the eighteen o'clock line due east
    assert sundial._hour_angle(52.0, 6) == pytest.approx(-90.0)
    assert sundial._hour_angle(52.0, 18) == pytest.approx(90.0)


def test_below_the_equator_the_dial_mirrors_itself():
    # the morning hours come on the east side and the gnomon points at true south
    assert sundial._hour_angle(-52.0, 9) == pytest.approx(38.24, abs=0.01)
    assert sundial._hour_angle(-52.0, 15) == pytest.approx(-38.24, abs=0.01)
    made = dial(latitude=-52.0)
    gnomon = of_kind(made, sundial.PANEL_LABELS["gnomon"])[0]
    q = placed(gnomon)
    assert float(q[:, 1].max()) <= 1e-9, "the gnomon stands on the south side"
    assert "true south" in made["note"]
    assert "true north" in dial()["note"]


def axis_of(line):
    """The centre line of an engraved hour line: its start and its unit direction."""
    q = np.asarray(line, dtype=float)
    a, b = 0.5 * (q[0] + q[1]), 0.5 * (q[2] + q[3])
    return a, (b - a) / float(np.hypot(*(b - a)))


@pytest.mark.parametrize("lat", (52.0, 35.0, -35.0, -52.0))
def test_the_hour_lines_fan_out_on_the_side_of_the_gnomon(lat):
    # the shadow falls away from the sun: north of the gnomon above the equator, south of
    # it below - the side the gnomon itself stands on - so every hour line between 6 and
    # 18 o'clock runs into that half of the plate
    made = dial(latitude=lat)
    gnomon = placed(of_kind(made, sundial.PANEL_LABELS["gnomon"])[0])
    side = math.copysign(1.0, float(gnomon[:, 1].mean()))
    lines, _hours = sundial._hour_lines(lat, 0.0, "round", SIZE, T, 7, 17)
    for line in lines:
        _a, d = axis_of(line)
        assert side * float(d[1]) > 0.0
    # and 15:00 runs east of the noon line, 9:00 west of it, on both sides of the equator
    for hour, east in ((15, True), (9, False)):
        lines, _hours = sundial._hour_lines(lat, 0.0, "round", SIZE, T, hour, hour + 1)
        _a, d = axis_of(lines[0])
        assert (float(d[0]) > 0.0) == east


@pytest.mark.parametrize("lat", (52.0, -35.0))
def test_every_hour_line_radiates_from_the_face_of_the_gnomon_beside_it(lat):
    # a thick gnomon has two style edges: the morning lines come from the west face and
    # the afternoon lines from the east face, so each line, extended back, passes through
    # (±t/2, 0) - not through the centre of the dial
    for t in (3.0, 12.0):
        lines, _hours = sundial._hour_lines(lat, 0.0, "square", SIZE, t, 6, 18)
        for line in lines:
            a, d = axis_of(line)
            o = np.array([math.copysign(0.5 * t, float(d[0])) if abs(float(d[0])) > 1e-9
                          else math.copysign(0.5 * t, float(a[0])), 0.0])
            r = a - o
            assert abs(float(r[0] * d[1] - r[1] * d[0])) < 1e-6


@pytest.mark.parametrize("lat", (52.0, -52.0))
def test_no_engraving_lies_under_the_gnomon(lat):
    made = dial(latitude=lat)
    t, fit = sundial.T_DEFAULT, sundial.FIT_DEFAULT
    base = min(sundial.BASE_F * SIZE, sundial._line_stop(SIZE))
    sgn = math.copysign(1.0, lat)
    for loop in on_plate(made):
        q = np.asarray(loop, dtype=float)
        under = ((np.abs(q[:, 0]) < 0.5 * t - sundial.LINE_W)
                 & (sgn * q[:, 1] > 1e-6) & (sgn * q[:, 1] < base - 1e-6))
        assert not under.any()


@pytest.mark.parametrize("lat", (52.0, -35.0))
def test_the_hours_past_six_stay_behind_the_east_west_line(lat):
    # at 4 in the morning and 8 at night the hour angle is past 90 degrees: the lines run
    # beyond the east-west line, away from the noon line - not folded back onto 8 in the
    # afternoon and 4 in the afternoon
    assert abs(sundial._hour_angle(lat, 4)) > 90.0
    assert abs(sundial._hour_angle(lat, 20)) > 90.0
    assert math.copysign(1.0, sundial._hour_angle(lat, 4)) == \
        math.copysign(1.0, sundial._hour_angle(lat, 9))
    assert sundial._hour_angle(lat, 4) == pytest.approx(-sundial._hour_angle(lat, 20))
    # and they still agree with the tangent formula
    phi = math.radians(lat)
    for hour in (4, 5, 19, 20):
        th = math.radians(sundial._hour_angle(lat, hour))
        assert math.tan(th) == pytest.approx(math.sin(phi) * math.tan(math.radians(15 * (hour - 12))))


@pytest.mark.parametrize("kw", ({}, {"latitude": 15.0}, {"roman": True, "shape": "square"},
                                {"first": 4, "last": 20, "latitude": 60.0},
                                {"size": 100.0, "t": 12.0}, {"latitude": -35.0}))
def test_the_numbers_neither_touch_each_other_nor_the_lines(kw):
    made = dial(**kw)
    lines, _hours = sundial._hour_lines(kw.get("latitude", LAT), 0.0, kw.get("shape", "round"),
                                        kw.get("size", SIZE), kw.get("t", T),
                                        kw.get("first", FIRST), kw.get("last", LAST))
    text = on_plate(made)[len(lines):]
    assert text, "the numbers and the label are engraved"
    shapes = [mf.CrossSection([np.asarray(q, dtype=float)], mf.FillRule.EvenOdd) for q in text]
    ink = mf.CrossSection.batch_boolean(shapes, mf.OpType.Add)
    strokes = mf.CrossSection.batch_boolean(
        [mf.CrossSection([np.asarray(q, dtype=float)], mf.FillRule.NonZero) for q in lines],
        mf.OpType.Add)
    # no number lies on a line
    assert (ink ^ strokes).area() < 1e-6
    # and every number stands in the band beyond the ends of the lines
    r = sundial._line_stop(kw.get("size", SIZE))
    for q in text:
        assert float(np.hypot(*np.asarray(q, dtype=float).T).min()) > r


def test_the_longitude_correction_shifts_every_hour_angle():
    # every hour angle moves by the correction: the hour of the correction is the hour
    # of zero correction four degrees later (4 minutes of sun per degree)
    for h in (7, 9, 12, 15, 18):
        assert sundial._hour_angle(LAT, h, 4.0) == pytest.approx(
            sundial._hour_angle(LAT, h + 4.0 / 15.0, 0.0), abs=1e-9)
    # the noon line moves off the gnomon: no line stands at the noon angle any more
    made = dial(longitude_offset=4.0)
    assert all(e["angle"] != 0.0 for e in made["hours"])
    assert sundial._hour_angle(LAT, 12, 4.0) == pytest.approx(3.15, abs=0.01)


def test_the_roman_numbers_cycle_at_thirteen():
    assert sundial._hour_text(13, True) == "I"
    assert sundial._hour_text(12, True) == "XII"
    assert sundial._hour_text(18, True) == "VI"
    assert sundial._hour_text(6, True) == "VI"
    assert sundial._hour_text(7, False) == "7"
    assert sundial._hour_text(13, False) == "13"


# ------------------------------------------------------------------ the gnomon

@pytest.mark.parametrize("lat", (-66.0, -34.0, 10.0, 52.0, 66.0))
def test_the_style_rises_at_exactly_the_latitude_angle(lat):
    made = dial(latitude=lat)
    gnomon = of_kind(made, sundial.PANEL_LABELS["gnomon"])[0]
    q = np.asarray(gnomon.points, dtype=float)
    apex = q[int(np.argmax(q[:, 1]))]
    base = float(q[:, 0].max())
    assert base == pytest.approx(min(sundial.BASE_F * SIZE, sundial._line_stop(SIZE)))
    got = math.degrees(math.atan2(float(apex[1]), float(apex[0])))
    assert got == pytest.approx(abs(lat), abs=1e-6)


@pytest.mark.parametrize("lat", (52.0, -34.0))
def test_the_foot_of_the_style_sits_at_the_dial_centre(lat):
    made = dial(latitude=lat)
    gnomon = of_kind(made, sundial.PANEL_LABELS["gnomon"])[0]
    M = np.asarray(gnomon.matrix(), dtype=float)
    foot = (np.array([0.0, 0.0, 0.0, 1.0]) @ M.T)[:3]
    # the foot stands on the top of the plate, on the noon line, and the gnomon stands
    # centred on its thickness over the dial centre
    mans = boxgen.panels_to_manifolds(made["panels"])
    lo, hi = np.asarray(mans[1].bounding_box(), dtype=float).reshape(2, 3)
    assert float(foot[1]) == pytest.approx(0.0, abs=0.01)
    assert float(foot[2]) == pytest.approx(T, abs=0.01)
    assert abs(float(foot[0])) <= 0.5 * T + 0.01
    assert 0.5 * (float(lo[0]) + float(hi[0])) == pytest.approx(0.0, abs=0.01)


def test_the_tabs_pass_through_the_slots_and_the_parts_do_not_touch():
    for kw in ({}, {"latitude": -34.0, "size": 100.0, "t": 12.0},
               {"latitude": 66.0, "size": 400.0, "t": 3.0, "shape": "square"},
               {"t": 12.0, "fit": 0.5}, {"t": 3.0, "fit": 0.0, "first": 4, "last": 20}):
        made = dial(**kw)
        t = float(kw.get("t", T))
        mans = boxgen.panels_to_manifolds(made["panels"])
        # the plate and the gnomon do not intersect outside the slots
        assert (mans[0] ^ mans[1]).volume() < 1.0, f"{kw}: the parts touch"
        # the tabs pass through the slots: the gnomon fills the plate thickness exactly
        # where its tabs are - two tabs of 15 × t × t
        slab = mf.Manifold.cube([1e4, 1e4, t]).translate((-5e3, -5e3, 0.0))
        through = (mans[1] ^ slab).volume()
        assert through == pytest.approx(2.0 * sundial.TAB_L * t * t, rel=1e-6), f"{kw}: the tabs"
        assert float(np.asarray(mans[1].bounding_box(), dtype=float).reshape(2, 3)[0][2]) \
            == pytest.approx(0.0, abs=1e-6), f"{kw}: the tabs do not come out flush"


# ------------------------------------------------------------------ the hour lines

@pytest.mark.parametrize("shape", ("round", "square"))
def test_the_hour_lines_start_outside_the_gnomon_and_stay_on_the_plate(shape):
    for t in (3.0, 6.0, 12.0):
        lines, _hours = sundial._hour_lines(LAT, LON, shape, SIZE, t, FIRST, LAST)
        r_end = SIZE / 2.0 - sundial.MARGIN
        assert len(lines) >= 20
        # every line starts at the face of the gnomon or further out, and stays on the plate
        for line in lines:
            s = start_of(line)
            assert abs(float(s[0])) >= 0.5 * t - 1e-9
            assert float(np.abs(line).max()) <= SIZE / 2.0 + 1e-9
            assert math.hypot(*s) <= r_end + 1e-9


def test_six_to_eighteen_gives_thirteen_hour_lines_with_noon_as_two():
    # the convention: one entry per hour in "hours", the noon line counted once
    lines, hours = sundial._hour_lines(LAT, LON, "round", SIZE, T, FIRST, LAST)
    assert len(hours) == 13
    assert [e["hour"] for e in hours] == list(range(6, 19))
    assert hours[6]["angle"] == pytest.approx(0.0)      # the noon stands at the noon angle
    # the engraved lines: twelve whole hours, the noon as two lines at ±t/2 and the
    # twelve half hours - twenty-six in all
    assert len(lines) == 26
    noon = [q for q in lines if abs(float(start_of(q)[0])) == pytest.approx(0.5 * T)]
    assert len(noon) == 2
    assert sorted(float(start_of(q)[1]) for q in noon) == pytest.approx([25.0, 25.0])
    # the half hours are the shorter ones: they start further out than the hour lines,
    # measured from the face of the gnomon they radiate from
    r_half = sundial.HALF_R_IN_F * SIZE / 2.0
    starts = sorted(math.hypot(float(start_of(q)[0]) - math.copysign(0.5 * T, float(start_of(q)[0])),
                               float(start_of(q)[1])) for q in lines)
    assert starts[-12] == pytest.approx(r_half, abs=0.25)


def test_the_numbers_and_the_latitude_are_engraved():
    made = dial()
    lines, _hours = sundial._hour_lines(LAT, LON, "round", SIZE, T, FIRST, LAST)
    # every hour line is in the engrave list, with the numbers and the latitude mark
    for line in lines:
        assert any(np.allclose(q, line) for q in on_plate(made)), "a line is missing"
    assert len(made["engrave"]) > len(lines)            # numbers and the latitude mark
    # the engrave of the plate part goes with the plate, the gnomon has none
    assert len(made["parts"][0]["engrave"]) == len(made["engrave"])
    assert made["parts"][1]["engrave"] == []
    assert len(made["parts"][0]["holes"]) == 2          # the two slots of the joint
    assert len(made["cut"]) == 4                        # the plate, its slots, the gnomon
    # with fonts the numbers are there: more loops than lines, in both scripts
    from PySide6.QtGui import QGuiApplication
    from volura import fonts
    if QGuiApplication.instance() is not None and fonts.has_fonts():
        assert len(made["engrave"]) > len(lines) + 10
        assert len(dial(roman=True)["engrave"]) > len(lines) + 10


def test_the_layout_has_no_overlapping_parts():
    made = dial()
    boxes = []
    for part in made["parts"]:
        q = np.vstack([np.asarray(part["loop"], dtype=float)]
                      + [np.asarray(h, dtype=float) for h in part["holes"]])
        boxes.append((q.min(axis=0), q.max(axis=0)))
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            (a0, a1), (b0, b1) = boxes[i], boxes[j]
            overlap = (min(a1[0], b1[0]) - max(a0[0], b0[0]),
                       min(a1[1], b1[1]) - max(a0[1], b0[1]))
            assert min(overlap) <= 0.0, f"parts {i} and {j} overlap"
    arr = np.vstack([np.asarray(q, dtype=float) for q in made["cut"]])
    assert float(arr[:, 0].min()) == pytest.approx(0.0)
    assert float(arr[:, 1].min()) == pytest.approx(0.0)


@pytest.mark.parametrize("kw", ({}, {"shape": "square"}, {"latitude": -35.0}))
def test_the_engraving_lies_on_the_plate_as_laid_out(kw):
    # "engrave" goes with "cut": the lines and the numbers lie on the plate where the
    # layout put it, so a preview that draws both shows them on the plate
    made = dial(**kw)
    plate = mf.CrossSection([np.asarray(made["parts"][0]["loop"], dtype=float)],
                            mf.FillRule.NonZero)
    for q in made["engrave"]:
        loop = mf.CrossSection([np.asarray(q, dtype=float)], mf.FillRule.NonZero)
        assert (loop - plate).area() < 1e-6


def test_the_outlines_are_simple():
    # the shoelace area of every loop is the area it fills: nothing crosses itself
    made = dial()
    loops = [np.asarray(p.points, dtype=float) for p in made["panels"]]
    loops += [np.asarray(h, dtype=float) for h in made["panels"][0].holes]
    loops += [np.asarray(q, dtype=float) for q in made["engrave"]]
    for loop in loops:
        cs = mf.CrossSection([np.ascontiguousarray(loop)], mf.FillRule.NonZero)
        assert cs.area() == pytest.approx(abs(shoelace(loop)), abs=1e-3), "a loop crosses itself"

# ------------------------------------------------------------------ the refusals

def test_the_sundial_refuses_what_it_cannot_draw():
    with pytest.raises(ValueError) as got:            # too close to the equator
        dial(latitude=5.0)
    assert "tropics" in str(got.value)
    with pytest.raises(ValueError) as got:            # too close to the pole
        dial(latitude=70.0)
    assert "poles" in str(got.value)
    with pytest.raises(ValueError) as got:
        dial(first=12, last=10)
    assert "before" in str(got.value)
    with pytest.raises(ValueError) as got:
        dial(shape="hexagon")
    assert "round or square" in str(got.value)
    with pytest.raises(ValueError) as got:
        dial(longitude_offset=40.0)
    assert "-30" in str(got.value) and "30" in str(got.value)
    with pytest.raises(ValueError) as got:
        dial(size=50.0)
    assert "100" in str(got.value) and "400" in str(got.value)
    with pytest.raises(ValueError) as got:
        dial(t=20.0)
    assert "3" in str(got.value) and "12" in str(got.value)
    with pytest.raises(ValueError) as got:
        dial(first=21)
    assert "4" in str(got.value) and "20" in str(got.value)
    # the borders of every range are fine
    for kw in (dict(latitude=10.0), dict(latitude=-66.0), dict(longitude_offset=30.0),
               dict(longitude_offset=-30.0), dict(size=100.0), dict(size=400.0),
               dict(t=3.0), dict(t=12.0), dict(first=4, last=20), dict(shape="square")):
        assert dial(**kw), kw


# ------------------------------------------------------------------ in the window

def test_the_sundial_follows_the_trebuchet_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Sundial") == labels.index("Trebuchet") + 1


def test_the_command_puts_the_sundial_on_the_worksheet_in_one_undo_step(win, monkeypatch):
    seen = {}

    def fill(dlg):
        seen["title"] = dlg.windowTitle()
        seen["start"] = (dlg.latitude.value(), dlg.longitude.value(),
                         str(dlg.shape.currentData()), dlg.size.value(),
                         dlg.thickness.value(), dlg.first.value(), dlg.last.value(),
                         dlg.roman.isChecked())
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    made = dial()
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.sundial_dialog()
    assert seen["title"] == "Sundial"
    assert seen["start"] == (LAT, LON, "round", SIZE, T, FIRST, LAST, False)
    assert added, "the command added nothing"
    assert len(win.doc.undo_stack) == steps + 1, "the sundial is not one undo step"
    sheet = win.doc.sheet
    cut = sheet.default_layer("cut")
    engrave = sheet.default_layer("engrave")
    cut_paths = [p for p in added if p.layer == cut]
    engrave_paths = [p for p in added if p.layer == engrave]
    # the plate with its slots and the gnomon on the cut layer
    assert len(cut_paths) == len(made["cut"]) == 4
    # the hour lines, the numbers and the latitude mark on the engrave layer
    assert len(engrave_paths) == len(made["engrave"]) > 20
    assert all(p.closed and p.filled for p in added)
    assert {p.src for p in added} == {1, 2}, "every part keeps its source number"
    assert all(p in win.sheet_view.selected_paths() for p in added), "nothing is selected"
    assert "13 hour lines" in win.hint.text()
    assert "gnomon 52° high" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before, "one undo step does not undo all"


def test_the_command_fills_the_gaps_of_an_empty_options_dict(win):
    # make_sundial takes the defaults of the core for anything missing
    assert win.make_sundial({})
    assert win.make_sundial(None)


def test_the_settings_come_back(win, monkeypatch):
    seen = {}

    def fill(dlg):
        dlg.latitude.setValue(40.5)
        dlg.longitude.setValue(-7.0)
        dlg.shape.setCurrentIndex(dlg.shape.findData("square"))
        dlg.size.setValue(300.0)
        dlg.thickness.setValue(9.0)
        dlg.first.setValue(5)
        dlg.last.setValue(19)
        dlg.roman.setChecked(True)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.sundial_dialog()
    s = app_module.Settings()
    assert s.sundial_latitude == 40.5 and s.sundial_longitude == -7.0
    assert s.sundial_shape == "square" and s.sundial_size == 300.0
    assert s.sundial_t == 9.0
    assert s.sundial_first == 5 and s.sundial_last == 19
    assert s.sundial_roman is True

    def look(dlg):
        seen["start"] = (dlg.latitude.value(), dlg.longitude.value(),
                         str(dlg.shape.currentData()), dlg.size.value(),
                         dlg.thickness.value(), dlg.first.value(), dlg.last.value(),
                         dlg.roman.isChecked())
        return QDialog.Rejected

    monkeypatch.setattr(app_module.QDialog, "exec", look)
    assert win.sundial_dialog() is None
    assert seen["start"] == (40.5, -7.0, "square", 300.0, 9.0, 5, 19, True), seen


def test_the_dialog_says_the_hours_and_the_gnomon(win):
    dlg = SundialDialog(win)
    assert dlg.note.text().splitlines()[0] == "13 hour lines, gnomon 52° high, 200 × 200 mm"
    assert dlg.note.text().splitlines()[1] == dial()["note"]
    assert dlg.ok.isEnabled()
    assert dlg.latitude.minimum() == pytest.approx(-66.0)
    assert dlg.latitude.maximum() == pytest.approx(66.0)
    dlg.close()


def test_the_dialog_shows_what_is_wrong(win):
    from volura import theme
    dlg = SundialDialog(win)
    # a latitude too close to the equator: the line says so and nothing can be placed
    dlg.latitude.setValue(5.0)
    QCoreApplication.processEvents()
    assert "tropics" in dlg.note.text()
    assert theme.color("invalid") in dlg.note.styleSheet()
    assert not dlg.ok.isEnabled()
    dlg.latitude.setValue(LAT)
    assert dlg.ok.isEnabled()
    assert theme.color("invalid") not in dlg.note.styleSheet()
    # the first hour after the last: the same
    dlg.first.setValue(19)
    dlg.last.setValue(8)
    QCoreApplication.processEvents()
    assert "before" in dlg.note.text()
    assert not dlg.ok.isEnabled()
    dlg.close()


def test_the_preview_draws_the_plate_and_the_gnomon_footprint(win):
    dlg = SundialDialog(win)
    dlg.preview.setFixedSize(480, 300)
    dlg.show()
    QCoreApplication.processEvents()
    img = dlg.preview.grab().toImage()
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    ink = int(np.count_nonzero(a[:, :, :3].min(axis=2) < 200))
    assert ink > 500, "the preview drew nothing"
    grey = int(np.count_nonzero((np.abs(a[:, :, :3].astype(int)
                                       - np.array([216, 216, 216])).sum(axis=2)) < 30))
    assert grey > 50, "the footprint of the gnomon is not drawn"
    dlg.size.setValue(300.0)
    QCoreApplication.processEvents()
    img = dlg.preview.grab().toImage()
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    more = int(np.count_nonzero(a[:, :, :3].min(axis=2) < 200))
    assert more > 200, "the preview drew nothing after a change"
    assert more != ink, "the preview did not change with the sundial"
    dlg.close()


def test_the_part_names_follow_the_language_picked_after_import():
    from volura import i18n
    old = i18n.language()
    try:
        i18n.set_language("en")
        assert [str(p.name) for p in dial()["panels"]] == ["Dial plate", "Gnomon"]
        assert "true north" in dial()["note"]
        i18n.set_language("nl")
        assert [str(p.name) for p in dial()["panels"]] == ["Wijzerplaat", "Gnomon"]
        assert "echte noorden" in dial()["note"]
    finally:
        i18n.set_language(old or "en")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))