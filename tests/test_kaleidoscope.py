"""Kaleidoscopes: a tube that holds three mirror strips in a triangle and a cell for beads.

`kaleidoscope.kaleidoscope` gives the tube, the object cell and the loose ring as one closed volume
of three pieces on `z = 0`: the tube stands on its eye end over a floor with a peep hole, holds
`mirrors` strips of `mirror_w` by `mirror_t` millimetres face-in around its axis - their reflecting
sides form a polygon of side `mirror_w` and the bore is that polygon grown outwards by `mirror_t +
fit` - and carries an outside thread over its last ten millimetres; the cell screws onto that
thread with `fit` millimetres of play and takes two clear discs of its `disc_d`; the ring stands
between the discs.

These tests weigh the kaleidoscope against that: three pieces on the bed, built in under three
seconds; the strips fit the bore without running into the tube and into each other, and a strip
grown by the fit cannot get in, so they are held; the side of the polygon the strips stand on is
`mirror_w`; the peep hole is open; the wall stands; the cell screws down onto the thread without
running into it and its bore takes the disc; every number out of range is refused; and the dialog
that builds the kaleidoscope, remembers it and stands in the menu between French Cleat and Label
Plate.

Run with:  python -m pytest tests/test_kaleidoscope.py
"""
import math
import os
import re
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from PySide6.QtWidgets import QApplication  # noqa: E402

from volura import kaleidoscope  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

BASE = dict(mirror_w=30.0, length=150.0, mirror_t=2.0, mirrors=3, wall=2.0, fit=0.3)
#: mm³ of sliver a boolean leaves behind where two faces of the parts coincide exactly
SLIVER = 1e-4
#: mm³ two parts may share before they count as running into each other
FREE = 1.0


def part(**kw) -> mf.Manifold:
    return kaleidoscope.kaleidoscope(**dict(BASE, **kw))


def numbers(**kw) -> dict:
    return kaleidoscope.sizes(**dict(BASE, **kw))


def bbox(m):
    """The bounding box of a manifold as (low, high)."""
    b = np.asarray(m.bounding_box(), dtype=float)
    return b[:3], b[3:]


def overlap(m, probe) -> float:
    """How much of two solids is the same: nothing when they only touch."""
    return (m ^ probe).volume()


def split(m):
    """The three pieces of a kaleidoscope as (tube, cell, ring), by how tall they stand."""
    ps = sorted(m.decompose(), key=lambda p: bbox(p)[1][2] - bbox(p)[0][2])
    assert len(ps) == 3, "the kaleidoscope is not three pieces"
    return ps[2], ps[1], ps[0]


def on_axis(p) -> mf.Manifold:
    """A piece with its axis on the z axis and its bottom on z = 0."""
    lo, hi = bbox(p)
    return p.translate((-0.5 * (lo[0] + hi[0]), -0.5 * (lo[1] + hi[1]), -lo[2]))


def a_refl(s) -> float:
    """mm from the axis to a reflecting side of the strips: the polygon of side `mirror_w`."""
    return 0.5 * s["mirror_w"] / math.tan(math.pi / s["mirrors"])


def strip(s, k, grow=0.0) -> mf.Manifold:
    """Mirror strip k as the user cuts it: `mirror_w` by `mirror_t` by `length`, its reflecting
    side on a side of the polygon of the strips, standing on its ledges 1 mm above the floor.

    `grow` makes the strip fatter across its section, the reflecting side inwards and the back
    outwards, to check that the bore holds it and no more.
    """
    n = s["mirrors"]
    w, t = s["mirror_w"] + 2.0 * grow, s["mirror_t"] + 2.0 * grow
    box = mf.Manifold.cube([w, t, s["length"]]) \
        .translate((-0.5 * w, a_refl(s) - grow, kaleidoscope.FLOOR + kaleidoscope.LEDGE))
    return box.rotate((0.0, 0.0, 360.0 * (k + 0.5) / n - 90.0))


def rod(r, angle, z, reach=0.5, wide=0.5) -> mf.Manifold:
    """A thin rod that ends at radius `r` from the axis, pointing outwards at `angle`, at height
    `z`: it reaches from `r - reach` to `r`, so it feels the plastic that starts at `r`."""
    return (mf.Manifold.cube([reach, wide, wide])
            .translate((r - reach, -0.5 * wide, z - 0.5 * wide))
            .rotate((0.0, 0.0, angle)))


def face_distance(tube, s, k) -> float:
    """mm from the axis to a face of the bore of `tube`, by feeling where the plastic starts."""
    angle = 360.0 * (k + 0.5) / s["mirrors"]
    z = 0.5 * s["height"]
    lo, hi = 0.0, 0.5 * s["tube_d"] + 1.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if overlap(tube, rod(mid, angle, z)) > SLIVER:
            hi = mid
        else:
            lo = mid
    return hi


# ------------------------------------------------------------------ the piece

def test_the_default_is_one_valid_volume_of_three_pieces_on_the_bed():
    t0 = time.monotonic()
    m = part()
    assert time.monotonic() - t0 < 3.0, "the kaleidoscope took too long to build"
    assert m.status() == mf.Error.NoError and not m.is_empty()
    tube, cap, ring = split(m)
    s = numbers()
    lo, hi = bbox(m)
    assert lo[2] == pytest.approx(0.0, abs=1e-6), "the kaleidoscope does not stand on the bed"
    assert np.allclose(lo[:2], -hi[:2], atol=1e-3), "not centred in x and y"
    assert bbox(tube)[1][2] - bbox(tube)[0][2] == pytest.approx(s["height"], abs=1e-3)
    assert bbox(cap)[1][2] - bbox(cap)[0][2] \
        == pytest.approx(kaleidoscope.THREAD_LEN + kaleidoscope.CELL_DEPTH
                         + kaleidoscope.LIP, abs=1e-3)
    assert bbox(ring)[1][2] - bbox(ring)[0][2] == pytest.approx(kaleidoscope.RING_H, abs=1e-3)


def test_a_square_kaleidoscope_is_three_pieces_too():
    m = part(mirrors=4)
    assert m.status() == mf.Error.NoError
    split(m)


@pytest.mark.parametrize("kw", (
    dict(mirror_w=15.0, length=80.0, mirror_t=1.0, wall=1.6, fit=0.1),
    dict(mirror_w=60.0, length=300.0, mirror_t=4.0, mirrors=4, wall=4.0, fit=0.6)))
def test_the_extremes_build_too(kw):
    t0 = time.monotonic()
    m = part(**kw)
    assert time.monotonic() - t0 < 3.0, "a kaleidoscope at its extremes took too long"
    assert m.status() == mf.Error.NoError
    split(m)
    lo, hi = bbox(m)
    assert lo[2] == pytest.approx(0.0, abs=1e-6)


# ------------------------------------------------------------------ the strips

@pytest.mark.parametrize("n", (3, 4))
def test_the_strips_fit_the_bore(n):
    """The strips stand face-in on the polygon of the bore: none of them runs into the tube, and
    two neighbouring strips do not run into each other either."""
    s = numbers(mirrors=n)
    tube = on_axis(split(part(mirrors=n))[0])
    for k in range(n):
        assert overlap(tube, strip(s, k)) < FREE, "a strip runs into the tube"
    for k in range(n):
        assert overlap(strip(s, k), strip(s, (k + 1) % n)) < FREE, \
            "two strips run into each other"


@pytest.mark.parametrize("n", (3, 4))
def test_the_strips_cannot_fall_over(n):
    """A strip grown by the fit across its section does not get into the bore: the bore is cut
    exactly for the strips with their fit, so they are held and cannot tip over."""
    s = numbers(mirrors=n)
    tube = on_axis(split(part(mirrors=n))[0])
    grow = s["fit"] + 0.3
    for k in range(n):
        assert overlap(tube, strip(s, k, grow)) > 0.0, "a strip is loose in the bore"


@pytest.mark.parametrize("n", (3, 4))
def test_the_polygon_of_the_strips_is_as_wide_as_the_mirror(n):
    """The reflecting sides of the strips stand on a polygon of side `mirror_w`: the faces of the
    bore are `mirror_t + fit` behind those sides, and that is what the tube is cut to."""
    s = numbers(mirrors=n)
    tube = on_axis(split(part(mirrors=n))[0])
    for k in range(n):
        d = face_distance(tube, s, k)
        side = 2.0 * (d - s["mirror_t"] - s["fit"]) * math.tan(math.pi / n)
        assert side == pytest.approx(s["mirror_w"], abs=0.01), \
            "the polygon of the strips is not as wide as the mirror"


def test_the_peep_hole_is_open():
    """A rod of 5 mm through the floor on the axis finds no plastic: the eye looks straight
    through the peep hole."""
    s = numbers()
    tube = on_axis(split(part())[0])
    peep = mf.Manifold.cylinder(kaleidoscope.FLOOR + 2.0, 2.5, 2.5, 64) \
        .translate((0.0, 0.0, -1.0))
    assert overlap(tube, peep) < FREE, "the peep hole is not open"


def test_the_wall_stands_between_the_bore_and_the_outside():
    """The outside of the tube is the circumradius of the bore plus the wall: the corners of the
    bore carry at least `wall` millimetres of plastic."""
    s = numbers()
    tube = on_axis(split(part())[0])
    z = 0.5 * s["height"]
    angle = 180.0 / s["mirrors"]            # the middle of a face of the bore, not a corner
    reach, wide = 0.5, 0.5

    def start(r):
        """A rod that stands on radius `r` and reaches outwards from it."""
        return (mf.Manifold.cube([reach, wide, wide])
                .translate((r, -0.5 * wide, z - 0.5 * wide))
                .rotate((0.0, 0.0, angle)))

    lo, hi = 0.0, 0.5 * s["tube_d"] + 1.0
    for _ in range(40):                       # where the plastic of the tube ends outwards
        mid = 0.5 * (lo + hi)
        if overlap(tube, start(mid)) > SLIVER:
            lo = mid                          # the rod still stands in plastic
        else:
            hi = mid
    assert lo - s["bore_r"] >= s["wall"] - 0.01, "the wall is thinner than asked"


# ------------------------------------------------------------------ the cell

def test_the_cell_screws_onto_the_thread_without_running_into_it():
    """The cell screwed home over the thread of the tube shares no plastic with it: one turn of
    the thread is one pitch down, so the cell a pitch up and a turn round sits exactly home."""
    s = numbers()
    tube, cap, _ring = split(part())
    tube, cap = on_axis(tube), on_axis(cap)
    home = s["height"] - kaleidoscope.THREAD_LEN
    screwed = cap.translate((0.0, 0.0, home + s["pitch"])).rotate((0.0, 0.0, 360.0))
    assert overlap(tube, screwed) < FREE, "the cell runs into the tube"
    assert overlap(tube, cap.translate((0.0, 0.0, home))) < FREE, "the cell runs into the tube"


def test_the_bore_of_the_cell_takes_the_disc():
    """A clear disc of the diameter the note says, 2 mm thick, lies in the chamber of the cell
    without running into it."""
    s = numbers()
    cap = on_axis(split(part())[1])
    d = float(re.search(r"discs of ([\d.]+) mm", kaleidoscope.kaleido_note(s)).group(1))
    disc = mf.Manifold.cylinder(2.0, 0.5 * d, 0.5 * d, 128) \
        .translate((0.0, 0.0, kaleidoscope.THREAD_LEN + kaleidoscope.CELL_DEPTH
                    - kaleidoscope.LIP - 2.0))
    assert overlap(cap, disc) < FREE, "the disc does not fit the cell"


def test_the_note_says_what_to_cut():
    s = numbers()
    note = kaleidoscope.kaleido_note(s)
    assert note == "Three mirror strips of 30 × 150 mm; two clear discs of {:.1f} mm".format(
        s["disc_d"])
    four = kaleidoscope.kaleido_note(numbers(mirrors=4))
    assert four.startswith("Four mirror strips of 30 × 150 mm;")


# ------------------------------------------------------------------ the numbers

@pytest.mark.parametrize("kw", (dict(mirror_w=10.0), dict(length=400.0), dict(mirrors=5),
                                dict(fit=1.0), dict(mirror_t=0.5), dict(wall=0.5),
                                dict(mirrors=2), dict(mirrors=3.5)))
def test_a_number_out_of_range_is_refused(kw):
    with pytest.raises(ValueError):
        kaleidoscope.sizes(**dict(BASE, **kw))
    with pytest.raises(ValueError):
        kaleidoscope.kaleidoscope(**dict(BASE, **kw))


@pytest.mark.parametrize("bad", (float("nan"), float("inf"), None, "wide"))
def test_a_number_that_is_no_number_is_refused(bad):
    for key in ("mirror_w", "length", "mirror_t", "mirrors", "wall", "fit"):
        with pytest.raises(ValueError):
            kaleidoscope.sizes(**dict(BASE, **{key: bad}))


def test_sizes_reports_the_kaleidoscope():
    s = kaleidoscope.sizes(mirror_w=40.0, length=200.0, mirror_t=3.0, mirrors=4, wall=3.0,
                           fit=0.5)
    assert s["mirror_w"] == 40.0 and s["length"] == 200.0 and s["mirror_t"] == 3.0
    assert s["mirrors"] == 4 and s["wall"] == 3.0 and s["fit"] == 0.5
    assert s["tube_d"] > 2.0 * s["bore_r"], "the thread crests stand inside the wall"
    assert s["chamber"] == kaleidoscope.CELL_DEPTH
    assert s["height"] == 200.0 + kaleidoscope.FLOOR


# ------------------------------------------------------------------ the interface

def test_the_dialog_builds_a_kaleidoscope_and_remembers_it(monkeypatch, tmp_path):
    from PySide6.QtCore import QCoreApplication
    from PySide6.QtWidgets import QApplication, QDialog
    app = QApplication.instance() or QApplication(sys.argv[:1])
    import volura.app as app_module
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    w = app_module.MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()

    def fill(dlg):
        dlg.mirror_w.setValue(25.0)
        dlg.length.setValue(120.0)
        dlg.mirror_t.setValue(1.5)
        dlg.mirrors.setCurrentIndex(1)
        dlg.wall.setValue(2.5)
        dlg.fit.setValue(0.4)
        s = kaleidoscope.sizes(mirror_w=25.0, length=120.0, mirror_t=1.5, mirrors=4, wall=2.5,
                               fit=0.4)
        assert "Four mirror strips" in dlg.info.text(), "the dialog does not show the note"
        assert "{:.1f}".format(s["disc_d"]) in dlg.info.text(), \
            "the dialog does not say how wide the discs are"
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    try:
        w.kaleidoscope_dialog()
        deadline = time.monotonic() + 30.0
        while len(w.doc.groups) < 1 and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.005)
        assert len(w.doc.groups) == 1, "no kaleidoscope in the model"
        assert [g.name for g in w.doc.groups] == ["Kaleidoscope"], "the group has another name"
        m = w.doc.groups[0].ents.to_manifold()
        split(m)
        lo, hi = bbox(m)
        assert lo[2] == pytest.approx(0.0, abs=1e-6), "the kaleidoscope does not stand on the bed"
        settings = app_module.Settings()
        assert (settings.kaleidoscope_mirror_w, settings.kaleidoscope_length,
                settings.kaleidoscope_mirror_t, settings.kaleidoscope_mirrors,
                settings.kaleidoscope_wall, settings.kaleidoscope_fit) == \
            (25.0, 120.0, 1.5, 4, 2.5, 0.4)
        labels = [a.text().replace("&", "").replace("…", "")
                  for a in w.flat_actions(w.parts_category("Home and Desk"))]
        assert labels.index("Kaleidoscope") == labels.index("French Cleat") + 1, \
            "the kaleidoscope does not stand after the French Cleat"
        assert labels.index("Kaleidoscope") == labels.index("Label Plate") - 1, \
            "the kaleidoscope does not stand before the Label Plate"
        assert w.doc.undo() and not w.doc.groups, "one undo does not take the kaleidoscope away"
    finally:
        for key, value in (("kaleidoscope_mirror_w", 30.0), ("kaleidoscope_length", 150.0),
                           ("kaleidoscope_mirror_t", 2.0), ("kaleidoscope_mirrors", 3),
                           ("kaleidoscope_wall", 2.0), ("kaleidoscope_fit", 0.3)):
            setattr(w.settings, key, value)
        w.settings.save()
        w.doc.dirty = False
        w.close()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))