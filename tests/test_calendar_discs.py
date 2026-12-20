"""Perpetual Calendar: a calendar of turning discs for the laser.

`volura.calendar_discs` draws a calendar as data: the front plate with its three windows
and its pin holes, the day, the date and the month disc with their labels engraved round
their rim, the spacer that holds the discs and the back plate with its keyhole hanger. The
window puts the cut loops on the cut layer and the labels on the engrave layer in one undo
step.

These tests measure the discs, their labels and the windows (with a fake font, so they run
the same everywhere), the refusals (a plate outside its sizes, a sheet or a pin outside
theirs, labels that do not fit) and the place in the interface (the Laser and Mill menu
next to Clock Face, the dialog that remembers its settings, the layers in one undo step).

Run with:  python -m pytest tests/test_calendar_discs.py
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
from volura import calendar_discs, fonts, i18n  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

OPTIONS = {"w": 120.0, "h": 160.0, "t": 3.0, "pin_d": 4.0, "grip": 8.0, "short": True,
           "ridges": True, "family": "", "bold": False}


def boxes(text, height):
    """A fake font: every label one rectangle, 0.6 of the height wide per character.

    The tests measure the geometry of the calendar with letters that are known exactly, so
    they come out the same on a machine with fonts and on one without."""
    w = 0.6 * float(height) * len(str(text))
    return [np.array([[0.0, 0.0], [w, 0.0], [w, float(height)], [0.0, float(height)]],
                     dtype=float)]


def calendar(**over):
    """A calendar from the settings of `OPTIONS`, with `over` on top."""
    o = dict(OPTIONS)
    o.update(over)
    return calendar_discs.calendar(w=o["w"], h=o["h"], t=o["t"], pin_d=o["pin_d"],
                                   grip=o["grip"], short=o["short"], letters=boxes,
                                   ridges=o["ridges"])


def part(made, key):
    """The part of a calendar by its name."""
    return next(p for p in made["parts"] if p["name"] == calendar_discs.tr(key))


def disc(made, kind):
    """(centre, radius, labels) of one disc of a calendar."""
    for k, centre, radius, n in made["discs"]:
        if k == kind:
            return np.array(centre, dtype=float), radius, n
    raise AssertionError(f"no {kind} disc")


def need_fonts():
    if not fonts.has_fonts():
        pytest.skip("this system has no fonts, so there are no letters to test")


def ink(widget):
    """How many pixels of a widget are not white: what its paintEvent drew."""
    img = widget.grab().toImage().convertToFormat(QImage.Format_ARGB32)
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    return int(np.count_nonzero(a[:, :, :3].min(axis=2) < 200))


def circles(loops):
    """The loops of `loops` that are a circle: (loop, centre, radius). The centre is the
    mean of the points, which is exact for a circle sampled all the way round."""
    out = []
    for q in loops:
        q = np.asarray(q, dtype=float)
        c = q.mean(axis=0)
        r = np.hypot(q[:, 0] - c[0], q[:, 1] - c[1])
        if r.max() - r.min() < 1e-9:
            out.append((q, c, float(r.mean())))
    return out


def bounds(loops) -> np.ndarray:
    """The (low, high) of the box the loops fill."""
    pts = np.vstack([np.asarray(q, dtype=float) for q in loops])
    return pts.min(axis=0), pts.max(axis=0)


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()            # handle the deferred initial view now
    w.resize(900, 600)
    w.settings.pcal_w = OPTIONS["w"]
    w.settings.pcal_h = OPTIONS["h"]
    w.settings.pcal_t = OPTIONS["t"]
    w.settings.pcal_pin = OPTIONS["pin_d"]
    w.settings.pcal_grip = OPTIONS["grip"]
    w.settings.pcal_short = OPTIONS["short"]
    w.settings.pcal_ridges = OPTIONS["ridges"]
    w.settings.pcal_family = ""
    w.settings.pcal_bold = False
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


# ------------------------------------------------------------------ the parts

def test_a_calendar_has_six_parts_and_the_front_carries_no_letters():
    made = calendar()
    assert [p["name"] for p in made["parts"]] == [
        calendar_discs.tr("Front plate"), calendar_discs.tr("Day disc"),
        calendar_discs.tr("Date disc"), calendar_discs.tr("Month disc"),
        calendar_discs.tr("Spacer"), calendar_discs.tr("Back plate")]
    assert part(made, "Front plate")["engrave"] == [], "nothing is engraved on the front"
    assert all(p["cut"] and all(len(q) >= 3 for q in p["cut"]) for p in made["parts"])
    assert made["size"] == (120.0, 160.0)


def test_the_discs_carry_seven_thirty_one_and_twelve_labels():
    made = calendar()
    assert [(k, n) for k, _c, _r, n in made["discs"]] == [("day", 7), ("date", 31),
                                                          ("month", 12)]
    assert len(part(made, "Day disc")["engrave"]) == 7
    assert len(part(made, "Date disc")["engrave"]) == 31
    assert len(part(made, "Month disc")["engrave"]) == 12


# ------------------------------------------------------------------ the labels

def test_the_labels_stand_at_even_angles_round_their_disc():
    made = calendar()
    for kind in ("day", "date", "month"):
        centre, _radius, n = disc(made, kind)
        angles = sorted(math.degrees(math.atan2(float(q[:, 1].mean() - centre[1]),
                                                float(q[:, 0].mean() - centre[0]))) % 360.0
                        for q in part(made, calendar_discs.DISC_NAMES[kind])["engrave"])
        steps = [(angles[(i + 1) % n] - angles[i]) % 360.0 for i in range(n)]
        assert max(steps) - min(steps) < 0.1, f"the labels of the {kind} disc are not even"
        top = [a for a in angles if abs(a - 90.0) < 0.05]
        assert len(top) == 1 and top[0] == pytest.approx(90.0, abs=0.05), \
            "a label stands at 12 o'clock"


def test_every_label_is_inside_its_disc_and_clear_of_the_pin_hole():
    made = calendar()
    hole_r = 0.5 * (OPTIONS["pin_d"] + calendar_discs.HOLE_FIT)
    for kind in ("day", "date", "month"):
        centre, radius, n = disc(made, kind)
        for q in part(made, calendar_discs.DISC_NAMES[kind])["engrave"]:
            r = np.hypot(np.asarray(q, dtype=float)[:, 0] - centre[0],
                         np.asarray(q, dtype=float)[:, 1] - centre[1])
            assert r.max() <= radius - calendar_discs.MARGIN + 1e-6, "the label is too far out"
            assert r.min() >= hole_r + calendar_discs.MARGIN - 1e-6, "the label is on the hole"


def test_no_two_labels_touch_and_each_stays_in_its_own_slice():
    made = calendar()
    for kind in ("day", "date", "month"):
        centre, radius, n = disc(made, kind)
        loops = part(made, calendar_discs.DISC_NAMES[kind])["engrave"]
        half = 180.0 / n
        for i, q in enumerate(loops):
            q = np.asarray(q, dtype=float)
            a0 = math.degrees(math.atan2(float(q[:, 1].mean() - centre[1]),
                                         float(q[:, 0].mean() - centre[0]))) % 360.0
            for x, y in q[:, :2]:
                a = math.degrees(math.atan2(float(y) - centre[1], float(x) - centre[0])) % 360.0
                assert abs((a - a0 + 180.0) % 360.0 - 180.0) <= half + 1e-6, \
                    f"a label of the {kind} disc reaches into its neighbour"


# ------------------------------------------------------------------ the plate

def test_the_discs_do_not_overlap_and_each_sticks_out_by_its_grip():
    made = calendar(grip=10.0)
    where = {"day": (0.0, -1.0), "date": (0.0, -1.0), "month": (1.0, 0.0)}
    for i, (k1, c1, r1, _n) in enumerate(made["discs"]):
        for k2, c2, r2, _n in made["discs"][i + 1:]:
            d = math.hypot(c1[0] - c2[0], c1[1] - c2[1])
            assert d > r1 + r2 + 1.0, f"the {k1} and the {k2} disc overlap"
    grip = 10.0
    day, r_day, _n = disc(made, "day")
    assert -grip - 0.5 <= day[0] - r_day <= -grip + 0.5, "the day disc is out at the left"
    month, r_month, _n = disc(made, "month")
    assert month[0] + r_month - OPTIONS["w"] == pytest.approx(grip, abs=0.5), \
        "the month disc is out at the right"
    date, r_date, _n = disc(made, "date")
    assert -grip - 0.5 <= date[1] - r_date <= -grip + 0.5, "the date disc is out at the bottom"


def test_the_window_of_a_disc_shows_the_label_that_stands_at_the_top():
    made = calendar()
    front = part(made, "Front plate")["cut"]
    centres = [np.array(centre, dtype=float) for _k, centre, _r, _n in made["discs"]]
    windows = [np.asarray(q, dtype=float) for q in front
               if not np.allclose(np.asarray(q).min(axis=0), [0.0, 0.0])
               and not any(np.allclose(np.asarray(q).mean(axis=0), c, atol=0.5)
                           for c in centres)]
    assert len(windows) == 3, "three windows in the front plate"
    for kind in ("day", "date", "month"):
        centre, _radius, n = disc(made, kind)
        loops = part(made, calendar_discs.DISC_NAMES[kind])["engrave"]
        top = min(loops, key=lambda q: abs(math.degrees(
            math.atan2(float(np.asarray(q, dtype=float)[:, 1].mean() - centre[1]),
                       float(np.asarray(q, dtype=float)[:, 0].mean() - centre[0]))) - 90.0))
        lo, hi = np.asarray(top, dtype=float).min(axis=0), np.asarray(top, dtype=float).max(axis=0)
        room = [q for q in windows
                if q[:, 0].min() - 1e-6 <= lo[0] and q[:, 0].max() + 1e-6 >= hi[0]
                and q[:, 1].min() - 1e-6 <= lo[1] and q[:, 1].max() + 1e-6 >= hi[1]]
        assert len(room) == 1, f"the label at the top of the {kind} disc is not in a window"
        q = room[0]
        assert 0.5 * (q[:, 0].min() + q[:, 0].max()) == pytest.approx(centre[0], abs=1e-6), \
            "the window stands over the middle of its disc"
        assert q[:, 1].min() > centre[1], "the window is above the middle of the disc"


def test_the_pin_holes_of_the_front_the_discs_and_the_back_are_concentric():
    made = calendar()
    pin_r = 0.5 * OPTIONS["pin_d"]
    hole_r = 0.5 * (OPTIONS["pin_d"] + calendar_discs.HOLE_FIT)
    for kind, centre, radius, _n in made["discs"]:
        at = np.array(centre, dtype=float)
        seen = []
        for name in ("Front plate", calendar_discs.DISC_NAMES[kind], "Back plate"):
            found = [(c, r) for _q, c, r in circles(part(made, name)["cut"])
                     if np.allclose(c, at, atol=1e-6)]
            assert found, f"no hole for the {kind} disc in the {name}"
            seen += found
        for c, _r in seen:
            assert np.abs(c - at).max() < 0.01, "the pin holes are not concentric"
        assert sum(1 for _c, r in seen if abs(r - pin_r) < 1e-6) == 2, "front and back"
        assert sum(1 for _c, r in seen if abs(r - hole_r) < 1e-6) == 1, "the disc turns on it"


# ------------------------------------------------------------------ the spacer

@pytest.mark.parametrize("kind", ["day", "date", "month"])
def test_neighbouring_labels_keep_air_between_them(kind):
    """The labels used to touch at their inner corners - "28293031" read as one number."""
    import manifold3d as mf
    texts = calendar_discs.disc_labels(kind)
    placed, (_w, height), _r = calendar_discs._labels_of(kind, 42.0 if kind == "date" else 26.4,
                                                          texts, boxes, 2.1)
    gap = calendar_discs.LABEL_GAP * height
    hulls = [mf.CrossSection([np.ascontiguousarray(q) for q in lab], mf.FillRule.NonZero).hull()
             for lab in placed]
    half = 0.5 * gap - 0.02
    for i, a in enumerate(hulls):
        b = hulls[(i + 1) % len(hulls)]
        grown = (a.offset(half, mf.JoinType.Round) ^ b.offset(half, mf.JoinType.Round)).area()
        assert grown < 1e-6, f"labels {texts[i]} and {texts[(i + 1) % len(texts)]} nearly touch"


def test_the_pockets_of_the_spacer_hold_the_discs_and_open_at_the_grip():
    made = calendar()
    spacer = part(made, "Spacer")["cut"]
    plate = max(spacer, key=lambda q: abs(np.asarray(q)[:, 0].max() - np.asarray(q)[:, 0].min())
                * abs(np.asarray(q)[:, 1].max() - np.asarray(q)[:, 1].min()))
    lo, hi = bounds([plate])
    assert np.allclose(lo, [0.0, 0.0]) and np.allclose(hi, [OPTIONS["w"], OPTIONS["h"]]), \
        "the spacer is the outline of the plate"
    # the spacer is the plate less the pockets: no loop of it runs outside the plate (the
    # laser cuts no circles through the air beside it)
    for q in spacer:
        q = np.asarray(q, dtype=float)
        assert q[:, 0].min() >= -1e-6 and q[:, 1].min() >= -1e-6
        assert q[:, 0].max() <= OPTIONS["w"] + 1e-6 and q[:, 1].max() <= OPTIONS["h"] + 1e-6
    import manifold3d as mf
    region = mf.CrossSection([np.ascontiguousarray(q) for q in spacer], mf.FillRule.EvenOdd)
    edge = {"day": (0.0, None), "month": (OPTIONS["w"], None), "date": (None, 0.0)}
    for kind, centre, radius, _n in made["discs"]:
        at = np.array(centre, dtype=float)
        t = np.linspace(0.0, 2.0 * np.pi, 180, endpoint=False)
        # a disc a millimetre wider than the disc itself, less a hair, stays clear of the
        # spacer: the pocket is a millimetre wider than the disc all round
        room = calendar_discs.POCKET_FIT - 0.05
        disc = mf.CrossSection([np.ascontiguousarray(
            at + (radius + room) * np.column_stack([np.cos(t), np.sin(t)]))])
        assert (disc ^ region).area() < 1e-3, f"the {kind} disc rubs on the spacer"
        # and the pocket is open at the edge where the grip sticks out: the point of the
        # edge nearest to the disc's centre is not in the spacer
        ex, ey = edge[kind]
        probe = np.array([ex if ex is not None else at[0], ey if ey is not None else at[1]])
        dot = mf.CrossSection([np.ascontiguousarray(
            probe + 0.3 * np.column_stack([np.cos(t), np.sin(t)]))])
        assert (dot ^ region).area() < 0.5 * dot.area(), \
            f"the pocket of the {kind} disc is not open at its edge"


def test_the_back_plate_hangs_on_a_keyhole_below_the_top():
    made = calendar()
    back = part(made, "Back plate")["cut"]
    round_loops = {id(q) for q, _c, _r in circles(back)}
    hanger = [np.asarray(q, dtype=float) for q in back
              if id(q) not in round_loops and not np.allclose(np.asarray(q).min(axis=0),
                                                              [0.0, 0.0])]
    assert len(hanger) == 1, "one keyhole hanger in the back plate"
    q = hanger[0]
    assert q[:, 1].max() == pytest.approx(OPTIONS["h"] - calendar_discs.KEYHOLE_BELOW, abs=1e-6)
    assert 0.5 * (q[:, 0].min() + q[:, 0].max()) == pytest.approx(0.5 * OPTIONS["w"], abs=1e-6)
    assert q[:, 1].min() > 0.0, "the hanger is inside the plate"


# ------------------------------------------------------------------ the language

def test_the_labels_are_the_days_and_the_months_of_this_language():
    assert calendar_discs.day_labels()[:2] == ["MON", "TUE"]
    assert calendar_discs.day_labels(False)[-1] == "Sunday"
    assert calendar_discs.month_labels()[-1] == "DEC"
    assert calendar_discs.month_labels(False)[0] == "January"
    assert calendar_discs.date_labels()[-1] == "31"
    try:
        assert i18n.set_language("nl") == "nl"
        assert calendar_discs.day_labels()[:3] == ["MA", "DI", "WO"]
        assert calendar_discs.day_labels(False)[0] == "maandag"
        assert calendar_discs.month_labels()[2] == "MRT"
        assert calendar_discs.month_labels(False)[1] == "februari"
        made = calendar()
        assert part(made, "Day disc")["name"] == "Dagschijf"
        assert part(made, "Front plate")["name"] == "Voorplaat"
    finally:
        i18n.set_language("en")


# ------------------------------------------------------------------ the layout

def test_the_parts_lie_side_by_side_with_a_gap_between_them():
    made = calendar()
    laid = calendar_discs.layout(made, gap=6.0)
    assert [p["name"] for p in laid] == [p["name"] for p in made["parts"]]
    x = 0.0
    for part_laid, part_made in zip(laid, made["parts"]):
        loops = part_laid["cut"] + part_laid["engrave"]
        lo, hi = bounds(loops)
        assert lo[1] == pytest.approx(0.0, abs=1e-9), "the bottoms are on one line"
        assert lo[0] == pytest.approx(x, abs=1e-6), "the parts follow each other"
        assert len(part_laid["cut"]) == len(part_made["cut"])
        assert len(part_laid["engrave"]) == len(part_made["engrave"])
        lo_made, hi_made = bounds(part_made["cut"] + part_made["engrave"])
        assert np.allclose(hi - lo, hi_made - lo_made), "the part keeps its size"
        x = float(hi[0]) + 6.0
    tight = calendar_discs.layout(made, gap=0.0)
    lo0, hi0 = bounds(tight[0]["cut"] + tight[0]["engrave"])
    lo1, _hi1 = bounds(tight[1]["cut"] + tight[1]["engrave"])
    assert lo1[0] == pytest.approx(hi0[0], abs=1e-6), "without a gap the parts touch"


# ------------------------------------------------------------------ what is refused

def test_a_plate_a_sheet_or_a_pin_outside_its_range_is_refused():
    with pytest.raises(ValueError, match="80 x 100"):
        calendar(w=60.0, h=80.0)
    with pytest.raises(ValueError, match="400 x 500"):
        calendar(w=401.0)
    with pytest.raises(ValueError):
        calendar(t=12.0)
    with pytest.raises(ValueError):
        calendar(pin_d=1.0)
    with pytest.raises(ValueError):
        calendar(grip=40.0)
    calendar(w=80.0, h=100.0)                 # the bounds themselves are fine
    calendar(w=400.0, h=500.0)
    calendar(t=1.0, pin_d=2.0, grip=2.0)


def test_labels_that_do_not_fit_say_which_disc():
    def wide_digits(text, height):
        """A fake font with very wide digits: only the date disc falls apart."""
        wide = str(text)[0].isdigit()
        per = 1.5 if wide else 0.6
        w = per * float(height) * len(str(text))
        return [np.array([[0.0, 0.0], [w, 0.0], [w, float(height)], [0.0, float(height)]],
                         dtype=float)]

    with pytest.raises(ValueError, match="Date disc"):
        calendar_discs.calendar(w=80.0, h=100.0, letters=wide_digits)
    assert calendar_discs.calendar(w=80.0, h=100.0, letters=boxes)


def test_letters_that_draw_nothing_are_refused():
    with pytest.raises(ValueError, match="Day disc"):
        calendar_discs.calendar(letters=lambda text, height: [])
    with pytest.raises(ValueError, match="Day disc"):
        calendar_discs.calendar(letters=lambda text, height: [np.zeros((1, 2))])


def test_a_grip_that_takes_the_pin_holes_out_of_the_plate_is_refused():
    small = min(0.22 * 80.0, 0.18 * 100.0)          # the small discs of an 80 x 100 plate
    reach = small - 0.5 * OPTIONS["pin_d"] - calendar_discs.EDGE
    with pytest.raises(ValueError, match="pin holes"):
        calendar(w=80.0, h=100.0, grip=reach + 1.0)
    assert calendar(w=80.0, h=100.0, grip=reach)    # the grip itself is fine


def test_without_ridges_the_discs_are_a_circle_and_a_hole():
    made = calendar(ridges=False)
    for kind in ("Day disc", "Date disc", "Month disc"):
        assert len(part(made, kind)["cut"]) == 2, "the rim and the hole, and nothing else"
    with_ridges = calendar()
    for kind, n in (("Day disc", 7), ("Date disc", 31), ("Month disc", 12)):
        assert len(part(with_ridges, kind)["cut"]) == 2 + n, "a ridge between every pair"


def test_the_extremes_of_the_size_the_pin_and_the_grip_work():
    for over in ({"w": 80.0, "h": 100.0}, {"w": 400.0, "h": 500.0}, {"pin_d": 2.0},
                 {"pin_d": 8.0}, {"t": 1.0}, {"t": 10.0}, {"grip": 2.0},
                 {"w": 80.0, "h": 100.0, "pin_d": 8.0, "grip": 2.0}):
        made = calendar(**over)
        assert made["size"][:2] == (over.get("w", 120.0), over.get("h", 160.0))
        assert len(made["parts"]) == 6


def test_the_long_names_need_a_plate_wide_enough_for_them():
    with pytest.raises(ValueError, match="Month disc"):
        calendar(short=False)
    made = calendar(short=False, w=300.0, h=300.0)
    assert len(part(made, "Month disc")["engrave"]) == 12
    assert calendar_discs.day_labels(False)[0] == "Monday"


# ------------------------------------------------------------------ with the real font

def test_the_calendar_comes_out_of_the_font_too():
    need_fonts()
    made = calendar_discs.calendar()
    assert all(p["cut"] for p in made["parts"])
    assert sum(len(p["engrave"]) for p in made["parts"]) >= 50, "every label has its letters"


# ------------------------------------------------------------------ in the window

def test_the_perpetual_calendar_follows_the_clock_face_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Perpetual Calendar") == labels.index("Clock Face") + 1


def test_the_command_puts_the_parts_and_the_labels_on_the_layers_in_one_undo_step(win,
                                                                                 monkeypatch):
    monkeypatch.setattr(calendar_discs, "font_letters",
                        lambda family=None, bold=False: boxes)
    made = calendar()
    laid = calendar_discs.layout(made)
    n_cut = sum(len(p["cut"]) for p in laid)
    n_eng = sum(len(p["engrave"]) for p in laid)
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.make_perpetual_calendar(OPTIONS)
    assert added and len(added) == n_cut + n_eng, "every loop of the calendar is on a layer"
    assert len(win.doc.undo_stack) == steps + 1, "the calendar is not one undo step"
    cut = win.doc.sheet.default_layer("cut")
    engrave = win.doc.sheet.default_layer("engrave")
    on = lambda name: [p for p in added if p.layer == name]  # noqa: E731
    assert len(on(cut)) == n_cut and len(on(engrave)) == n_eng == 50
    assert all(p.closed and p.filled for p in added)
    assert all(p in win.sheet_view.selected_paths() for p in added)
    shift = {}
    for name in ("Day disc", "Date disc", "Month disc"):
        made_part = part(made, name)
        laid_part = next(p for p in laid if p["name"] == name)
        lo_made, _hi = bounds(made_part["cut"] + made_part["engrave"])
        lo_laid, _hi = bounds(laid_part["cut"] + laid_part["engrave"])
        shift[name] = np.asarray(lo_laid, dtype=float) - np.asarray(lo_made, dtype=float)
    for kind, name in (("day", "Day disc"), ("date", "Date disc"), ("month", "Month disc")):
        centre, radius, n = disc(made, kind)
        near = [p for p in on(engrave)
                if np.hypot(*(np.asarray(p.pts, dtype=float).mean(axis=0)
                              - np.asarray(centre, dtype=float) - shift[name])) < radius]
        assert len(near) == n, f"the {kind} disc has {n} labels on the engrave layer"
    assert "6 parts" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before


def test_a_calendar_that_does_not_fit_is_a_clear_text(win, monkeypatch):
    monkeypatch.setattr(calendar_discs, "font_letters",
                        lambda family=None, bold=False: boxes)
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    assert win.make_perpetual_calendar({**OPTIONS, "w": 60.0}) is None
    assert win.doc.sheet.paths == before, "nothing is added when the calendar fails"
    assert len(win.doc.undo_stack) == steps
    assert "80 x 100" in win.hint.text()


def test_an_accepted_dialog_puts_the_calendar_on_the_worksheet(win, monkeypatch):
    monkeypatch.setattr(calendar_discs, "font_letters",
                        lambda family=None, bold=False: boxes)

    def fill(dlg):
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    made = calendar()
    laid = calendar_discs.layout(made)
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.perpetual_calendar_dialog()
    assert added and len(added) == (sum(len(p["cut"]) for p in laid)
                                    + sum(len(p["engrave"]) for p in laid))
    assert len(win.doc.undo_stack) == steps + 1
    win.doc.undo()
    assert win.doc.sheet.paths == before


def test_the_dialog_starts_at_the_last_values_and_remembers_the_new_ones(win, monkeypatch):
    monkeypatch.setattr(calendar_discs, "font_letters",
                        lambda family=None, bold=False: boxes)
    seen = []

    def fill(dlg):
        seen.append((dlg.width.value(), dlg.height.value(), dlg.thickness.value(),
                     dlg.pin.value(), dlg.grip.value(), dlg.short.isChecked(),
                     dlg.ridges.isChecked(), dlg.bold.isChecked()))
        if len(seen) == 1:
            dlg.width.setValue(150.0)
            dlg.grip.setValue(12.0)
            dlg.short.setChecked(False)
            dlg.ridges.setChecked(False)
            return QDialog.Accepted
        return QDialog.Rejected

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.perpetual_calendar_dialog()
    assert seen[0] == (pytest.approx(120.0), pytest.approx(160.0), pytest.approx(3.0),
                       pytest.approx(4.0), pytest.approx(8.0), True, True, False)
    assert (win.settings.pcal_w, win.settings.pcal_grip) == (150.0, 12.0)
    assert win.settings.pcal_short is False and win.settings.pcal_ridges is False
    s = app_module.Settings()
    assert (s.pcal_w, s.pcal_h, s.pcal_t, s.pcal_pin) == (150.0, 160.0, 3.0, 4.0)
    assert s.pcal_short is False and s.pcal_ridges is False
    win.perpetual_calendar_dialog()
    assert seen[1] == (pytest.approx(150.0), pytest.approx(160.0), pytest.approx(3.0),
                       pytest.approx(4.0), pytest.approx(12.0), False, False, False), \
        "the next dialog starts where the last one left off"


def test_the_preview_draws_the_assembled_calendar(win, monkeypatch):
    monkeypatch.setattr(calendar_discs, "font_letters",
                        lambda family=None, bold=False: boxes)
    from volura.sheet_dialogs import PerpetualCalendarDialog
    dlg = PerpetualCalendarDialog(win)
    dlg.preview.set_calendar(calendar())
    QCoreApplication.processEvents()
    assert ink(dlg.preview) > 100, "the preview drew nothing"
    dlg.preview.set_calendar(None)
    QCoreApplication.processEvents()      # an empty calendar says "no cut lines", no crash
    dlg.close()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))