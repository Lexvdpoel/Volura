"""Periscopes for the laser: a long tube that lets you look over a wall.

`volura.periscope` turns the size of two mirrors and a length into a periscope for the
laser: a finger-jointed tube with a window near the top at the front and the same
window near the bottom at the back, two mirrors at 45° inside and four holder strips
per mirror. These tests measure the tube, the windows, the mirrors in their slot, the
light path, the 3D model without overlaps, the layout of the flat parts, what is
refused, and the command in the window.

Run with:  python -m pytest tests/test_periscope.py
"""
import math
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QMenu  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import boxgen, i18n, periscope  # noqa: E402
from volura.sheet_dialogs import PeriscopeDialog  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

MW, MH, MT = 50.0, 70.0, 2.0               # the mirrors of the tests
LENGTH, T, FIT = 400.0, 3.0, 0.2
S45 = math.sqrt(0.5)
IW, ID, IH = MW + 2.0 * FIT, (MH + MT) * S45 + 2.0 * FIT, LENGTH - 2.0 * T   # inner size
W, D, H = IW + 2.0 * T, ID + 2.0 * T, LENGTH                         # the outer size
WW, WH = MW - 4.0, MH * S45 - 4.0              # the window: the mirror less its margin
Z_TOP1 = H - 2.0 * T - 2.0                     # the top edge of the front window
Z_TOP0 = Z_TOP1 - WH
Z_BOT0 = 2.0 * T + 2.0                         # the bottom edge of the back window


@pytest.fixture(autouse=True)
def english():
    """The part names and the note are translated; the tests measure them in English."""
    old = i18n.language()
    i18n.set_language("en")
    yield
    i18n.set_language(old or "en")


def made(**kw):
    """A periscope of the test sizes, with what the test asks for."""
    kw.setdefault("mirror_w", MW)
    kw.setdefault("mirror_h", MH)
    kw.setdefault("mirror_t", MT)
    kw.setdefault("length", LENGTH)
    kw.setdefault("t", T)
    kw.setdefault("fit", FIT)
    return periscope.periscope(**kw)


def panel(made_, name, nth=0):
    """The panel with a name; the nth one when several parts carry that name."""
    hits = [p for p in made_["panels"] if p.name == name]
    assert len(hits) > nth, f"there is no {name} number {nth}"
    return hits[nth]


def panels_of(made_, name):
    return [p for p in made_["panels"] if p.name == name]


def part_boxes(made_):
    """The bounding box of every part of the layout: the loops of a part come one after
    the other in `cut`, the outline first."""
    boxes, i = [], 0
    for part in made_["parts"]:
        n = len(part["cut"])
        pts = np.vstack([np.asarray(q, dtype=float) for q in made_["cut"][i:i + n]])
        boxes.append((pts.min(axis=0), pts.max(axis=0)))
        i += n
    return boxes


def shoelace(loop):
    """The area a closed loop encloses, by the shoelace rule; negative when the loop
    runs clockwise."""
    p = np.asarray(loop, dtype=float)
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def mirror_centre(m):
    """The middle of the mirror's plane: its place matrix puts the base plane at half
    the thickness below it."""
    M = np.asarray(m.matrix(), dtype=float)
    q = np.asarray(m.placed(), dtype=float)
    return q.mean(axis=0) + 0.5 * float(m.thickness) * M[:3, 2]


def slot_edge(strip, n, near):
    """The point where the 45° face of a holder strip that lies closest to `near`
    meets the wall: the edge of the strip whose face runs parallel to the mirror with
    normal `n` and lies closest to it."""
    M = np.asarray(strip.matrix(), dtype=float)
    q = np.asarray(strip.placed(), dtype=float)
    extr = M[:3, 2]
    found, best = None, None
    for a, b in zip(q, np.roll(q, -1, axis=0)):
        nrm = np.cross(b - a, extr)
        ln = float(np.linalg.norm(nrm))
        if ln < 1e-9:
            continue
        if abs(float((nrm / ln) @ n)) < 0.99:
            continue
        d = abs(float((a - near) @ n))
        if best is None or d < best:
            found, best = a, d
    assert found is not None, "the strip has no face at 45° to the mirror"
    return found


# ------------------------------------------------------------------ the tube

def test_the_tube_is_as_wide_and_deep_as_the_mirror_asks():
    """The inner width is the mirror width plus the fit on each side, the inner depth
    the mirror at 45° plus the fit, and the tube is `length` high outside."""
    made_ = made()
    assert made_["size"] == pytest.approx((W, D, H))
    assert made_["size"][2] == pytest.approx(LENGTH)
    assert made_["size"][0] - 2.0 * T == pytest.approx(MW + 2.0 * FIT)
    assert made_["size"][1] - 2.0 * T == pytest.approx((MH + MT) * S45 + 2.0 * FIT)
    # the walls stand where the inner space says they do
    front = np.asarray(panel(made_, "Front").placed())
    back = np.asarray(panel(made_, "Back").placed())
    assert float(front[:, 1].max()) == pytest.approx(T)
    assert float(back[:, 1].min()) == pytest.approx(D - T)
    names = [p["name"] for p in made_["parts"]]
    assert names == ["Bottom", "Front", "Back", "Left", "Right", "Top",
                     "Mirror slope", "Mirror slope", "Mirror keeper", "Mirror keeper",
                     "Mirror slope", "Mirror slope", "Mirror keeper", "Mirror keeper"], names
    assert len(made_["panels"]) == 16          # the two mirrors stand in the tube too
    assert len(made_["cut"]) == sum(len(p["cut"]) for p in made_["parts"])


def test_the_windows_sit_near_the_top_and_the_bottom_clear_of_the_joints():
    """The front window near the top, its top edge t + 2 below the inner top; the back
    window near the bottom, its bottom edge t + 2 above the inner bottom; both inside
    their faces and a margin of t clear of the finger joints at the edges."""
    made_ = made()
    for name, lo, hi in (("Front", Z_TOP0, Z_TOP1), ("Back", Z_BOT0, Z_BOT0 + WH)):
        p = panel(made_, name)
        assert isinstance(p, boxgen.HoledPanel) and len(p.holes) == 1
        q = np.asarray(p.placed(np.asarray(p.holes[0])), dtype=float)
        assert float(q[:, 2].min()) == pytest.approx(lo)
        assert float(q[:, 2].max()) == pytest.approx(hi)
        assert float(q[:, 0].max() - q[:, 0].min()) == pytest.approx(WW)
        assert float(0.5 * (q[:, 0].min() + q[:, 0].max())) == pytest.approx(0.5 * W)
        # inside the face, and clear of the finger joints by a margin of t
        o = np.asarray(p.placed(), dtype=float)
        assert float(o[:, 2].min()) < lo and float(o[:, 2].max()) > hi
        assert lo - float(o[:, 2].min()) >= T - 1e-6
        assert float(o[:, 2].max()) - hi >= T - 1e-6
        assert q[:, 0].min() - float(o[:, 0].min()) >= T - 1e-6
        assert float(o[:, 0].max()) - q[:, 0].max() >= T - 1e-6
    # the distance between the centres of the two windows
    assert made_["offset"] == pytest.approx((Z_TOP1 - WH / 2.0) - (Z_BOT0 + WH / 2.0))


# ------------------------------------------------------------------ the mirrors

def test_the_mirrors_stand_at_45_between_slope_and_keeper():
    """Each mirror lies at 45° - the top one facing front and down, the bottom one
    back and up - inside the tube, held in the slot between its slope strips and its
    keeper strips: no intersection with them and a gap of at most the fit."""
    made_ = made()
    mirrors = panels_of(made_, "Mirror")
    assert len(mirrors) == 2
    slopes = panels_of(made_, "Mirror slope")
    keepers = panels_of(made_, "Mirror keeper")
    assert len(slopes) == 4 and len(keepers) == 4
    for m, nrm, groups in ((mirrors[0], periscope.N_TOP, (slopes[:2], keepers[:2])),
                           (mirrors[1], periscope.N_BOT, (slopes[2:], keepers[2:]))):
        M = np.asarray(m.matrix(), dtype=float)
        n = M[:3, 2]
        assert float(n @ nrm) == pytest.approx(1.0, abs=1e-9)
        angle = math.degrees(math.acos(min(1.0, abs(float(n @ nrm)))))
        assert angle <= 0.5
        assert float(m.thickness) == pytest.approx(MT)
        # the plane of the mirror lies inside the tube, with the fit to the walls
        q = np.asarray(m.placed(), dtype=float) + 0.5 * MT * n
        for k, (lo, hi) in enumerate(((T, W - T), (T, D - T), (T, H - T))):
            assert float(q[:, k].min()) >= lo - 1e-6 and float(q[:, k].max()) <= hi + 1e-6
        c = mirror_centre(m)
        # the mirror rests on the slope (gap 0) and the keeper holds it with the fit
        for strips, face, want in ((groups[0], c - 0.5 * MT * nrm, 0.0),
                                   (groups[1], c + 0.5 * MT * nrm, FIT)):
            for s in strips:
                g = float((slot_edge(s, nrm, face) - face) @ nrm)
                assert abs(g - want) <= FIT + 0.01, \
                    f"the mirror does not lie in its slot: {g}"
    # the top mirror is in front of the top window, the bottom one behind the bottom one
    front = np.asarray(panel(made_, "Front").placed(np.asarray(panel(made_, "Front").holes[0])))
    back = np.asarray(panel(made_, "Back").placed(np.asarray(panel(made_, "Back").holes[0])))
    ct, cb = mirror_centre(mirrors[0]), mirror_centre(mirrors[1])
    assert T < ct[1] < D - T and T < cb[1] < D - T
    assert front[:, 2].min() <= ct[2] <= front[:, 2].max()
    assert back[:, 2].min() <= cb[2] <= back[:, 2].max()


def test_the_mirror_does_not_touch_its_slope_or_keeper():
    made_ = made()
    mans = boxgen.panels_to_manifolds(made_["panels"])
    names = [str(p.name) for p in made_["panels"]]
    for a in (names.index("Mirror"), names.index("Mirror", names.index("Mirror") + 1)):
        for b, nm in enumerate(names):
            if b == a or nm not in ("Mirror slope", "Mirror keeper"):
                continue
            hit = mf.Manifold.batch_boolean([mans[a], mans[b]], mf.OpType.Intersect)
            assert hit.volume() < 1.0, f"{names[a]} and {nm} overlap"


def test_the_light_goes_in_the_top_window_and_out_the_bottom_window():
    """A ray from ahead enters the top window, hits the top mirror and goes straight
    down, hits the bottom mirror and leaves through the bottom window - traced with
    plane intersections against the plane of each mirror."""
    made_ = made()
    front = panel(made_, "Front")
    back = panel(made_, "Back")
    qf = np.asarray(front.placed(np.asarray(front.holes[0])), dtype=float)
    qb = np.asarray(back.placed(np.asarray(back.holes[0])), dtype=float)
    zt = float(0.5 * (qf[:, 2].min() + qf[:, 2].max()))
    xc = float(0.5 * (qf[:, 0].min() + qf[:, 0].max()))
    zb = float(0.5 * (qb[:, 2].min() + qb[:, 2].max()))
    pt, dirv = np.array([xc, 0.0, zt]), np.array([0.0, 1.0, 0.0])
    hits = []
    for _ in range(2):
        best = None
        for which, m in enumerate(panels_of(made_, "Mirror")):
            M = np.asarray(m.matrix(), dtype=float)
            n = M[:3, 2]
            p0 = M[:3, 3] + 0.5 * float(m.thickness) * n     # the plane of the mirror
            den = float(dirv @ n)
            if abs(den) < 1e-9:
                continue
            s = float((p0 - pt) @ n) / den
            if s <= 1e-6:
                continue
            if best is None or s < best[0]:
                best = (s, pt + s * dirv, n, which)
        assert best is not None, "the ray meets no mirror"
        s, hit, n, which = best
        hits.append((which, hit))
        dirv = dirv - 2.0 * float(dirv @ n) * n
        dirv /= float(np.linalg.norm(dirv))
        pt = hit
    # the top mirror first, then the bottom one; down the tube in between
    assert hits[0][0] == 0 and hits[1][0] == 1
    assert hits[0][1][2] == pytest.approx(zt) and hits[0][1][1] == pytest.approx(0.5 * D)
    assert hits[1][1][2] == pytest.approx(zb)
    # and it leaves through the bottom window, towards the eye behind the periscope
    assert dirv == pytest.approx([0.0, 1.0, 0.0], abs=1e-9)
    assert qb[:, 2].min() <= pt[2] <= qb[:, 2].max()
    assert qb[:, 0].min() <= pt[0] <= qb[:, 0].max()


# ------------------------------------------------------------------ in 3D and flat

def test_no_two_cut_parts_of_the_periscope_overlap():
    made_ = made()
    mans = boxgen.panels_to_manifolds(made_["panels"])
    names = [str(p.name) for p in made_["panels"]]
    for a in range(len(mans)):
        if names[a] == "Mirror":
            continue
        for b in range(a + 1, len(mans)):
            if names[b] == "Mirror":
                continue
            hit = mf.Manifold.batch_boolean([mans[a], mans[b]], mf.OpType.Intersect)
            assert hit.volume() < 1.0, \
                f"{names[a]} and {names[b]} overlap"


def test_the_outlines_are_simple_and_the_parts_lay_out_clear_of_each_other():
    made_ = made()
    for loop in made_["cut"]:
        area = shoelace(loop)
        man = mf.CrossSection([np.ascontiguousarray(np.asarray(loop, dtype=float))],
                              mf.FillRule.NonZero).extrude(1.0)
        assert abs(area) == pytest.approx(man.volume(), rel=1e-6, abs=1e-6), \
            "the outline is not a simple polygon"
        assert abs(area) > 1.0
    boxes = part_boxes(made_)
    allp = np.vstack(made_["cut"])
    assert float(allp[:, 0].max()) - float(allp[:, 0].min()) <= periscope.ROW_MAX + 1e-6
    assert float(allp[:, 1].min()) >= -1e-9
    for a in range(len(boxes)):
        for b in range(a + 1, len(boxes)):
            (alo, ahi), (blo, bhi) = boxes[a], boxes[b]
            dx = max(0.0, float(alo[0] - bhi[0]), float(blo[0] - ahi[0]))
            dy = max(0.0, float(alo[1] - bhi[1]), float(blo[1] - ahi[1]))
            assert max(dx, dy) >= periscope.CUT_GAP - 1e-6, \
                "two parts stand closer than the gap"


def test_the_mirrors_are_cut_only_when_they_are_asked_for():
    made_ = made()
    assert made_["mirrors"] == []
    assert not [p for p in made_["parts"] if p["name"] == "Mirror"]
    cm = made(cut_mirrors=True)
    assert len(cm["mirrors"]) == 2
    for loop in cm["mirrors"]:
        p = np.asarray(loop, dtype=float)
        assert float(p[:, 0].max() - p[:, 0].min()) == pytest.approx(MW)
        assert float(p[:, 1].max() - p[:, 1].min()) == pytest.approx(MH)
    assert len(cm["cut"]) == len(made_["cut"]), "the mirrors are not on the cut layer"


# ------------------------------------------------------------------ what is refused

@pytest.mark.parametrize("kw", (
        {"length": 150.0, "mirror_h": 150.0}, {"mirror_w": 10.0}, {"t": 8.0},
        {"mirror_t": 0.5}, {"mirror_h": 200.0}, {"fit": -0.1}, {"length": 1100.0}))
def test_what_the_periscope_refuses(kw):
    with pytest.raises(ValueError) as err:
        made(**kw)
    assert str(err.value), "the error says nothing"


def test_the_periscope_too_short_says_so():
    with pytest.raises(ValueError) as err:
        periscope.periscope(mirror_h=150.0, length=150.0)
    assert str(err.value) == "The periscope is too short for these mirrors"


def test_the_note_names_the_mirrors_and_the_rise():
    made_ = made()
    note = made_["note"]
    assert f"{MW:g} × {MH:g} mm" in note
    assert f"{round(made_['offset'])}" in note
    assert "Two mirrors" in note


def test_the_part_names_follow_the_language_picked_after_import():
    old = i18n.language()
    try:
        i18n.set_language("nl")
        names = [p.name for p in made()["panels"]]
        assert names[0] == "Onder" and names[1] == "Voorkant", names
        assert "Achter" in names and "Links" in names and "Rechts" in names
        assert names.count("Spiegelsteun") == 4 and names.count("Spiegelklem") == 4
        assert names.count("Spiegel") == 2, names
    finally:
        i18n.set_language(old or "en")


# ------------------------------------------------------------------ in the window

@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()
    w.resize(900, 700)
    # every setting the periscope tests rely on, whatever an earlier test stored
    w.settings.periscope_mirror_w = MW
    w.settings.periscope_mirror_h = MH
    w.settings.periscope_mirror_t = MT
    w.settings.periscope_length = LENGTH
    w.settings.periscope_t = T
    w.settings.periscope_fit = FIT
    w.settings.periscope_mirrors = False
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


def accept_with(**kw):
    """Patch `exec` so the dialog is filled with `kw` and accepted: a number to the
    spin boxes and True/False to the check box."""
    def fill(dlg):
        for key, value in kw.items():
            widget = getattr(dlg, key)
            if hasattr(widget, "setChecked"):
                widget.setChecked(bool(value))
            elif hasattr(widget, "value"):
                widget.setValue(float(value))
            else:
                widget.setValue(value)
        return QDialog.Accepted
    return fill


def test_the_periscope_follows_the_pinhole_camera_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Periscope") == labels.index("Pinhole Camera") + 1
    assert labels.index("Shadow Box") == labels.index("Periscope") + 1


def test_the_dialog_shows_the_size_and_the_rise_of_the_periscope(win):
    dlg = PeriscopeDialog(win)
    made_ = made()
    W_, D_, H_ = made_["size"]
    want = made_["note"] + "\n" + "{} parts, {} × {} × {} mm, the view rises {} mm".format(
        len(made_["parts"]), f"{round(W_, 1):g}", f"{round(D_, 1):g}", f"{round(H_, 1):g}",
        f"{round(made_['offset']):g}")
    assert dlg.info.text() == want
    assert dlg.ok.isEnabled()
    assert dlg.options()["mirror_w"] == pytest.approx(MW)
    assert dlg.cut_mirrors.text() == "Cut the mirrors too"
    dlg.reject()


def test_the_dialog_says_why_there_is_no_periscope(win):
    dlg = PeriscopeDialog(win)
    dlg.mirror_h.setValue(150.0)
    dlg.length.setValue(150.0)                 # too short for the mirrors
    assert not dlg.ok.isEnabled()
    assert dlg.info.text(), "the error says nothing"
    assert dlg.preview.made is None, "the preview still shows the last periscope"
    dlg.mirror_h.setValue(MH)
    dlg.length.setValue(LENGTH)
    assert dlg.ok.isEnabled()
    dlg.reject()


def test_the_preview_draws_the_tube_the_mirrors_and_the_ray(win):
    dlg = PeriscopeDialog(win)
    dlg.show()
    QCoreApplication.processEvents()
    img = dlg.preview.grab().toImage().convertToFormat(QImage.Format_ARGB32)
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    rgb = a[:, :, [2, 1, 0]].astype(int)            # ARGB32 in memory is blue first
    blue = (rgb[:, :, 2] > rgb[:, :, 0] + 25) & (rgb[:, :, 2] > rgb[:, :, 1] + 25)
    assert int(blue.sum()) > 20, "the mirrors are not drawn"
    dlg.reject()


def test_the_command_puts_the_parts_on_the_cut_layer_in_one_undo_step(win, monkeypatch):
    monkeypatch.setattr(app_module.QDialog, "exec",
                        accept_with(mirror_w=MW, mirror_h=MH, mirror_t=MT, length=LENGTH,
                                    t=T, fit=FIT, cut_mirrors=False))
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.periscope_dialog()
    made_ = made()
    assert added and len(added) == len(made_["cut"])
    assert len(win.doc.undo_stack) == steps + 1, "the periscope is not one undo step"
    cut = win.doc.sheet.default_layer("cut")
    assert all(p.layer == cut for p in added)
    assert all(p.closed for p in added)
    assert all(p in win.sheet_view.selected_paths() for p in added), "nothing is selected"
    assert "periscope" in win.hint.text()
    assert "mirror" not in win.doc.sheet.layers
    win.doc.undo()
    assert win.doc.sheet.paths == before, "one undo step does not undo all"


def test_the_command_puts_the_mirrors_on_their_own_layer_when_asked(win, monkeypatch):
    monkeypatch.setattr(app_module.QDialog, "exec",
                        accept_with(mirror_w=MW, mirror_h=MH, mirror_t=MT, length=LENGTH,
                                    t=T, fit=FIT, cut_mirrors=True))
    made_ = made(cut_mirrors=True)
    added = win.periscope_dialog()
    assert len(added) == len(made_["cut"]) + len(made_["mirrors"])
    on_mirror = [p for p in added if p.layer == "mirror"]
    assert len(on_mirror) == 2
    cut = win.doc.sheet.default_layer("cut")
    assert len([p for p in added if p.layer == cut]) == len(made_["cut"])
    win.doc.undo()
    assert "mirror" not in win.doc.sheet.layers or \
        not [p for p in win.doc.sheet.paths if p.layer == "mirror"]


def test_the_settings_come_back_on_the_next_dialog(win, monkeypatch):
    monkeypatch.setattr(app_module.QDialog, "exec",
                        accept_with(mirror_w=60.0, mirror_h=80.0, mirror_t=3.0,
                                    length=500.0, t=4.0, fit=0.3, cut_mirrors=True))
    win.periscope_dialog()
    s = app_module.Settings()
    assert s.periscope_mirror_w == pytest.approx(60.0)
    assert s.periscope_mirror_h == pytest.approx(80.0)
    assert s.periscope_mirror_t == pytest.approx(3.0)
    assert s.periscope_length == pytest.approx(500.0)
    assert s.periscope_t == pytest.approx(4.0)
    assert s.periscope_fit == pytest.approx(0.3)
    assert s.periscope_mirrors

    seen = {}

    def look(dlg):
        seen["mirror_w"] = dlg.mirror_w.value()
        seen["mirror_h"] = dlg.mirror_h.value()
        seen["mirror_t"] = dlg.mirror_t.value()
        seen["length"] = dlg.length.value()
        seen["t"] = dlg.t.value()
        seen["fit"] = dlg.fit.value()
        seen["cut_mirrors"] = dlg.cut_mirrors.isChecked()
        return QDialog.Rejected

    monkeypatch.setattr(app_module.QDialog, "exec", look)
    assert win.periscope_dialog() is None
    assert seen == {"mirror_w": 60.0, "mirror_h": 80.0, "mirror_t": 3.0, "length": 500.0,
                    "t": 4.0, "fit": 0.3, "cut_mirrors": True}, seen


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))

@pytest.mark.parametrize("kw", ({}, {"mirror_t": 6.0, "fit": 0.0},
                                {"mirror_h": 150.0, "mirror_t": 1.0, "length": 600.0}))
def test_a_mirror_with_its_thickness_fits_between_the_front_and_the_back(kw):
    # at 45° the corners of a mirror reach its thickness further across than its
    # length alone: they must stay off the front and the back wall by the fit
    made_ = made(**kw)
    t = periscope.periscope.__defaults__[4]
    fit = kw.get("fit", FIT)
    D = made_["size"][1]
    mans = boxgen.panels_to_manifolds(made_["panels"])
    seen = 0
    for p, m in zip(made_["panels"], mans):
        if str(p.name) == periscope.PART_LABELS["mirror"]:
            b = m.bounding_box()
            assert b[1] >= t + fit - 0.01 and b[4] <= D - t - fit + 0.01, (b[1], b[4], D)
            seen += 1
    assert seen == 2


def test_the_mirrors_to_cut_lie_clear_of_each_other_and_of_the_parts():
    made_ = made(cut_mirrors=True)
    boxes = [(np.asarray(q).min(axis=0), np.asarray(q).max(axis=0))
             for q in made_["cut"] + made_["mirrors"]]
    outer = [b for b, q in zip(boxes, made_["cut"] + made_["mirrors"])]
    mirrors = boxes[len(made_["cut"]):]
    assert len(mirrors) == 2
    for i, (lo, hi) in enumerate(mirrors):
        assert hi[0] - lo[0] == pytest.approx(MW) and hi[1] - lo[1] == pytest.approx(MH)
        for j, (lo2, hi2) in enumerate(outer):
            if j == len(made_["cut"]) + i:
                continue
            apart = (hi[0] <= lo2[0] or hi2[0] <= lo[0] or hi[1] <= lo2[1] or hi2[1] <= lo[1])
            assert apart, (i, j)
