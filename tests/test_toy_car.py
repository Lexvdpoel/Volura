"""Toy cars: a little toy car or truck for the laser or the mill, built from stacked layers.

`volura.toy_car` draws the side profile of a car, a pickup, a bus or a truck with its two
wheel arches in the bottom edge, cuts it as many times as the layers asked for - the outer two
layers with the windows, the middle ones solid - and adds four wheels on two dowels and four
washers. The command lays every part on the cut layer and the hub rings on the engrave layer
in one undo step.

Run with:  python -m pytest tests/test_toy_car.py
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QDialogButtonBox, QMenu  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import toy_car  # noqa: E402
from volura.geom import point_in_polys  # noqa: E402
from volura.i18n import tr  # noqa: E402
from volura.sheet_dialogs import ToyCarDialog  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

L, H, T, WHEEL, AXLE, LAYERS = 120.0, 50.0, 6.0, 30.0, 6.2, 4


def car(**kw):
    """A toy car with the defaults of the dialog."""
    kw.setdefault("kind", "car")
    kw.setdefault("length", L)
    kw.setdefault("height", H)
    kw.setdefault("layers", LAYERS)
    kw.setdefault("t", T)
    kw.setdefault("wheel_d", WHEEL)
    kw.setdefault("axle_d", AXLE)
    return toy_car.toy_car(**kw)


def bbox(loops) -> tuple:
    """(low, high) of the loops."""
    pts = np.vstack([np.asarray(q, dtype=float) for q in loops])
    return pts.min(axis=0), pts.max(axis=0)


def diameter(loop) -> float:
    """The diameter of a circle loop, across its widest span."""
    lo, hi = bbox([loop])
    return float(max(hi[0] - lo[0], hi[1] - lo[1]))


def _orient(p, q, r) -> int:
    """The side of the line p-q that r stands on: 0 on it, 1 left, -1 right."""
    v = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    return 0 if abs(v) < 1e-9 else (1 if v > 0 else -1)


def _on(p, q, r) -> bool:
    """Whether the collinear point r lies on the segment p-q."""
    return (min(p[0], q[0]) - 1e-9 <= r[0] <= max(p[0], q[0]) + 1e-9 and
            min(p[1], q[1]) - 1e-9 <= r[1] <= max(p[1], q[1]) + 1e-9)


def segments_cross(a, b, c, d) -> bool:
    """Whether the segments a-b and c-d cross or touch."""
    o1, o2 = _orient(a, b, c), _orient(a, b, d)
    o3, o4 = _orient(c, d, a), _orient(c, d, b)
    if o1 != o2 and o3 != o4:
        return True
    return ((o1 == 0 and _on(a, b, c)) or (o2 == 0 and _on(a, b, d)) or
            (o3 == 0 and _on(c, d, a)) or (o4 == 0 and _on(c, d, b)))


def is_simple(loop) -> bool:
    """Whether the closed loop is a simple polygon: no two of its edges cross or touch."""
    q = np.asarray(loop, dtype=float)
    n = len(q)
    for i in range(n):
        a, b = q[i], q[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue                      # the first and the last edge share a point
            if segments_cross(a, b, q[j], q[(j + 1) % n]):
                return False
    return True


def clean(text):
    return text.replace("&", "").replace("…", "").replace("...", "").strip()


def menu_labels(win, title):
    for m in win.menuBar().findChildren(QMenu):
        if clean(m.title()) == title:
            return [clean(a.text()) for a in m.actions() if not a.isSeparator()]
    raise AssertionError(f"no menu {title}")


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()            # handle the deferred initial view now
    w.resize(900, 600)
    w.settings.toycar_kind = "car"
    w.settings.toycar_length = L
    w.settings.toycar_height = H
    w.settings.toycar_layers = LAYERS
    w.settings.toycar_t = T
    w.settings.toycar_wheel = WHEEL
    w.settings.toycar_axle = AXLE
    w.settings.toycar_hubs = True
    yield w
    w.doc.dirty = False
    w.close()


def fill_with(**kw):
    """Patch `exec` so the dialog is filled with `kw` and accepted: a number to the spin
    boxes, a kind to the combo and True/False to the check box."""
    def fill(dlg):
        for name, value in kw.items():
            dial = getattr(dlg, name)
            if isinstance(value, bool):
                dial.setChecked(value)
            elif isinstance(value, str):
                dial.setCurrentIndex(max(0, dial.findData(value)))
            else:
                dial.setValue(value)
        return QDialog.Accepted
    return fill


# ------------------------------------------------------------------ the profiles

@pytest.mark.parametrize("kind", list(toy_car.KINDS))
def test_every_kind_is_one_simple_polygon_of_its_length_and_height_with_two_arches(kind):
    made = car(kind=kind)
    profile = made["profile"]
    assert is_simple(profile), f"the {kind} profile crosses itself"
    lo, hi = bbox([profile])
    assert float(hi[0] - lo[0]) == pytest.approx(L, abs=0.5)
    assert float(hi[1] - lo[1]) == pytest.approx(H, abs=0.5)
    assert float(lo[1]) == pytest.approx(0.0), "the bottom of the car is on the bottom line"
    # two half-round cut-outs in the bottom edge: the air of the arch is out of the car,
    # the body above it is in
    for cx, cy, r in toy_car.arches(kind, L, WHEEL):
        assert not point_in_polys([profile], [cx, cy + 1.0]), "the arch is cut out"
        assert point_in_polys([profile], [cx, cy + r + 1.5]), "the body stands above it"


@pytest.mark.parametrize("kind", list(toy_car.KINDS))
def test_the_arches_stand_at_the_parts_of_the_length_of_the_kind(kind):
    parts = toy_car.ARCH_PARTS[kind]
    centres = [cx for cx, _cy, _r in toy_car.arches(kind, L, WHEEL)]
    assert centres == [parts[0] * L, parts[1] * L]


# ------------------------------------------------------------------ the stack of layers

@pytest.mark.parametrize("kind", list(toy_car.KINDS))
def test_the_body_is_layers_parts_with_the_windows_in_the_outer_two_only(kind):
    made = car(kind=kind, layers=5)
    body = tr("Body")
    bodies = [p for p in made["parts"] if p["name"] == body]
    assert len(bodies) == 5
    assert len(made["parts"]) == 5 + 4 + 4, "the body layers, the four wheels, the four washers"
    profile = made["profile"]
    for i, part in enumerate(bodies):
        loops = part["cut"]
        outer = i == 0 or i == 4
        n_windows = len(toy_car._windows(kind, L, H, WHEEL, profile))
        if outer:
            assert len(loops) == 1 + n_windows, "the outline with its arches and the windows"
            assert np.allclose(loops[0], profile), "the outer layers have the arched outline"
            continue
        assert len(loops) == 3, "the outline with its lugs and the two axle holes"
        assert np.allclose(loops[0], made["middle"]), "the middle layers share one outline"
        # the two axle holes stand at the centres of the arches
        for loop, (cx, cy, _r) in zip(loops[1:3], toy_car.arches(kind, L, WHEEL)):
            lo, hi = bbox([loop])
            assert 0.5 * (float(lo[0]) + float(hi[0])) == pytest.approx(cx)
            assert 0.5 * (float(lo[1]) + float(hi[1])) == pytest.approx(cy)
            assert diameter(loop) == pytest.approx(AXLE)


# ------------------------------------------------------------------ the windows

@pytest.mark.parametrize("kind", list(toy_car.KINDS))
def test_every_window_lies_inside_the_profile_clear_of_its_edges_and_the_arches(kind):
    made = car(kind=kind)
    profile = made["profile"]
    windows = toy_car._windows(kind, L, H, WHEEL, profile)
    assert windows, "every kind has at least one window"
    for win in windows:
        assert toy_car._nearest(profile, win)[0] >= toy_car.WINDOW_MARGIN, \
            "the window keeps its margin from the outline - the arches are edges of it too"
        for corner in win:
            assert point_in_polys([profile], corner), "the window lies inside the profile"


def test_the_bus_has_a_row_of_equal_windows_and_the_others_one():
    made = car(kind="bus")
    profile = made["profile"]
    windows = toy_car._windows("bus", L, H, WHEEL, profile)
    assert len(windows) >= 2, "the bus has a row of windows along its length"
    for one in windows[1:]:
        lo, hi = bbox([one])
        first_lo, first_hi = bbox([windows[0]])
        assert float(hi[1] - lo[1]) == pytest.approx(float(first_hi[1] - first_lo[1]))
        assert float(hi[0] - lo[0]) == pytest.approx(float(first_hi[0] - first_lo[0]))
    for kind in ("car", "pickup", "truck"):
        assert len(toy_car._windows(kind, L, H, WHEEL,
                                    car(kind=kind)["profile"])) == 1


# ------------------------------------------------------------------ the wheels and washers

@pytest.mark.parametrize("kind", list(toy_car.KINDS))
def test_the_wheels_stand_in_their_arches_with_clearance_and_reach_below_the_body(kind):
    made = car(kind=kind)
    profile = made["profile"]
    lo, _hi = bbox([profile])
    for cx, cy, r in toy_car.arches(kind, L, WHEEL):
        assert r - 0.5 * WHEEL >= 1.5, "the arch clears the wheel all round"
        # the wheel's centre is at the centre of the arch, on the line of the bottom edge,
        # so its bottom reaches below the body and the car rolls on its wheels
        assert (cy - 0.5 * WHEEL) <= float(lo[1]) - 2.0


def test_the_wheel_hole_is_a_press_fit_and_the_washer_wider_than_the_dowel():
    made = car()
    wheels = [p for p in made["parts"] if p["name"].startswith(tr("Wheel"))]
    washers = [p for p in made["parts"] if p["name"] == tr("Washer")]
    assert len(wheels) == 4 and len(washers) == 4
    for wheel in wheels:
        assert len(wheel["cut"]) == 2, "the disc and the hole the dowel stands in"
        assert diameter(wheel["cut"][0]) == pytest.approx(WHEEL)
        assert diameter(wheel["cut"][1]) == pytest.approx(AXLE - toy_car.PRESS)
    for washer in washers:
        assert len(washer["cut"]) == 2, "the ring and its hole"
        assert diameter(washer["cut"][0]) == pytest.approx(AXLE + toy_car.WASHER_OUT)
        assert diameter(washer["cut"][1]) == pytest.approx(AXLE + toy_car.PRESS)


def test_the_hub_rings_are_engraved_only_when_the_hubs_are_asked_for():
    made = car(hubs=True)
    wheels = [p for p in made["parts"] if p["name"].startswith(tr("Wheel"))]
    for wheel in wheels:
        assert len(wheel["engrave"]) == 1
        assert diameter(wheel["engrave"][0]) == pytest.approx(toy_car.HUB_FRAC * WHEEL)
    assert len(made["engrave"]) == 4, "the laid out row carries the four hub rings"
    plain = car(hubs=False)
    assert all(not p["engrave"] for p in plain["parts"])
    assert plain["engrave"] == []


# ------------------------------------------------------------------ the numbers

def test_the_dowel_reaches_across_the_stack_the_wheels_and_the_washers():
    made = car(layers=5, t=7.0)
    # through the three middle layers, then a washer and a wheel on either side
    assert made["dowel"] == pytest.approx(3 * 7.0 + 2 * (7.0 + 7.0) + 2.0)
    assert f"{made['dowel']:g}" in made["note"], "the note reports the dowel"


def test_the_cut_row_carries_every_loop_of_every_part():
    made = car()
    assert len(made["cut"]) == sum(len(p["cut"]) for p in made["parts"])
    lo, hi = bbox(made["cut"])
    assert float(lo[1]) == pytest.approx(0.0), "the row stands on the bottom line"
    assert float(lo[0]) == pytest.approx(0.0)


@pytest.mark.parametrize("kw, match", [
    ({"kind": "tank"}, "pickup"),
    ({"length": 40.0}, "between 60 and 300"),
    ({"length": 400.0}, "between 60 and 300"),
    ({"wheel_d": 80.0, "height": 80.0}, "touch"),
    ({"layers": 2}, "between 3 and 8"),
    ({"layers": 9}, "between 3 and 8"),
    ({"t": 2.0}, "between 3 and 12"),
    ({"axle_d": 11.0}, "between 3 and 10"),
    ({"height": 20.0}, "between 25 and 80"),
    ({"wheel_d": 80.0}, "between 15 and 50"),
])
def test_the_numbers_outside_their_range_are_an_error(kw, match):
    with pytest.raises(ValueError, match=match):
        car(**kw)


# ------------------------------------------------------------------ in the window

def test_the_toy_car_follows_the_name_train_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Toy Car") == labels.index("Name Train") + 1


def test_the_command_lays_every_part_on_the_cut_layer_and_the_hubs_on_the_engrave_layer(win,
                                                                                          monkeypatch):
    monkeypatch.setattr(app_module.QDialog, "exec", fill_with())
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.toy_car_dialog()
    sheet = win.doc.sheet
    cut = sheet.default_layer("cut")
    engrave = sheet.default_layer("engrave")
    made = car()
    assert added and len(win.doc.undo_stack) == steps + 1
    assert len(sheet.paths) == len(before) + len(added)
    assert len(added) == len(made["cut"]) + len(made["engrave"])
    cut_paths = [p for p in added if p.layer == cut]
    engr_paths = [p for p in added if p.layer == engrave]
    assert len(cut_paths) == len(made["cut"]), "every part is on the cut layer"
    assert len(engr_paths) == len(made["engrave"]) == 4, "the hub rings on the engrave layer"
    assert all(p.closed and p.filled for p in added)
    assert all(p in win.sheet_view.selected_paths() for p in added)
    assert "12 parts" in win.hint.text() and "38 mm" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before, "the car is one undo step"


def test_the_dialog_counts_the_parts_and_says_what_comes_out(win):
    dlg = ToyCarDialog(win)
    assert dlg.info.text() == "12 parts, a dowel of 38 mm twice"
    assert dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
    dlg.layers.setValue(6)
    assert dlg.info.text() == "14 parts, a dowel of 50 mm twice"
    dlg.wheel.setValue(80.0)
    assert "between 15 and 50" in dlg.info.text()
    assert not dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
    dlg.wheel.setValue(WHEEL)
    dlg.layers.setValue(LAYERS)
    dlg.kind.setCurrentIndex(dlg.kind.findData("truck"))
    assert dlg.info.text() == "12 parts, a dowel of 38 mm twice"
    assert dlg.bb.button(QDialogButtonBox.Ok).isEnabled()


def test_the_dialog_starts_at_the_last_values_and_remembers_the_new_ones(win, monkeypatch):
    seen = {}

    def fill(dlg):
        seen["title"] = dlg.windowTitle()
        seen["start"] = (str(dlg.kind.currentData()), dlg.length.value(), dlg.height.value(),
                         dlg.layers.value(), dlg.thickness.value(), dlg.wheel.value(),
                         dlg.axle.value(), dlg.hubs.isChecked())
        dlg.kind.setCurrentIndex(dlg.kind.findData("bus"))
        dlg.length.setValue(200.0)
        dlg.height.setValue(60.0)
        dlg.layers.setValue(3)
        dlg.thickness.setValue(9.0)
        dlg.wheel.setValue(25.0)
        dlg.axle.setValue(8.0)
        dlg.hubs.setChecked(False)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.settings.toycar_length = 150.0
    win.settings.toycar_height = 45.0
    win.settings.toycar_layers = 5
    win.settings.toycar_t = 4.0
    win.settings.toycar_wheel = 20.0
    win.settings.toycar_axle = 5.0
    win.settings.toycar_hubs = True
    win.toy_car_dialog()
    assert seen["title"] == "Toy Car"
    assert seen["start"] == ("car", pytest.approx(150.0), pytest.approx(45.0), 5,
                             pytest.approx(4.0), pytest.approx(20.0), pytest.approx(5.0), True)
    assert win.settings.toycar_kind == "bus"
    assert win.settings.toycar_length == pytest.approx(200.0)
    assert win.settings.toycar_height == pytest.approx(60.0)
    assert win.settings.toycar_layers == 3
    assert win.settings.toycar_t == pytest.approx(9.0)
    assert win.settings.toycar_wheel == pytest.approx(25.0)
    assert win.settings.toycar_axle == pytest.approx(8.0)
    assert win.settings.toycar_hubs is False
    s = app_module.Settings()
    assert s.toycar_wheel == pytest.approx(25.0), "the settings are saved"
    dlg = ToyCarDialog(win)
    assert str(dlg.kind.currentData()) == "bus", "the kind comes back on the next dialog"
    assert dlg.length.value() == pytest.approx(200.0)
    assert dlg.layers.value() == 3
    assert not dlg.hubs.isChecked()


@pytest.mark.parametrize("kind", list(toy_car.KINDS))
@pytest.mark.parametrize("axle", [3.0, 6.2, 10.0])
def test_every_dowel_hole_goes_through_wood(kind, axle):
    """Review: the axle hole once sat at the centre of the wheel arch, in the air the arch
    cuts away, so the dowel went through nothing. Every hole now has wood all round it in
    the layer it is cut in, and no layer has a hole in its arch."""
    import manifold3d as mf
    made = car(kind=kind, axle_d=axle, wheel_d=40.0, height=60.0)
    bodies = [p for p in made["parts"] if p["name"] == tr("Body")]
    middles = 0
    for part in bodies:
        outline = mf.CrossSection([np.asarray(part["cut"][0], dtype=float)],
                                  mf.FillRule.NonZero)
        for cx, cy, _r in toy_car.arches(kind, L, 40.0):
            ring = mf.CrossSection.circle(0.5 * axle + toy_car.AXLE_WALL - 0.05, 64) \
                .translate((cx, cy))
            inside = (ring - outline).area() < 1e-3
            holes = [q for q in part["cut"][1:]
                     if abs(diameter(q) - axle) < 1e-6
                     and np.allclose(np.asarray(q, dtype=float).mean(axis=0), (cx, cy),
                                     atol=0.2)]
            if holes:
                assert inside, f"{kind}: a dowel hole without wood all round it"
            else:
                assert not inside, "an outer layer keeps its arch"
        middles += any(abs(diameter(q) - axle) < 1e-6 for q in part["cut"][1:])
    assert middles == len(bodies) - 2, "every middle layer carries the dowels"
