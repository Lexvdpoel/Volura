"""Texture on a face: knurling, ribs or dimples cut into or raised on one flat face of a part.

`face_texture.textured()` reads a group and hands back new `Entities`: the pattern of the spec is
built in the frame of the face - the reading direction of `face_text`, its plane, its outline with
its holes - over the outline inset by the margin, and is subtracted from the part (cut) or joined
to it (raise). The part stays one closed volume, its faces keep their colors and the new faces of
a groove or a dimple wear the color of the part.

These tests weigh the part against what the feature promises: a knurl cut takes a plausible amount
of material off and leaves the bounding box and the margin band alone, ribs raise exactly the
depth above the face and nothing more, the dimples land on a hexagonal grid whose count matches
the grid estimate, a vertical face carries the pattern along its own reading direction, and what
cannot be printed is refused: a face too small for the margin, a pitch too small for the depth of
a V-groove and a face too large for the pitch. The place in the interface is checked too: the
action asks for one flat face and is only enabled with one, the command is one undo step that
keeps the name, the color and what the part remembers, a painted face elsewhere keeps its paint,
and the dialog previews over the model and remembers its values.

Run with:  python -m pytest tests/test_face_texture.py
"""
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import (QApplication, QDialog, QDialogButtonBox, QMenu)  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import face_texture, ops  # noqa: E402
from volura.brep import Entities  # noqa: E402
from volura.model import Document  # noqa: E402
from volura.part_dialogs import ENGRAVED_COLOR, RAISED_COLOR, FaceTextureDialog  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

MODIFY = "Modify"
GREEN = "#3aa655"
KNURL = face_texture.Spec()                        # the defaults: knurl, 2 mm, 0.6 mm, margin 2
TEXTURED_AREA = 36.0 * 36.0                        # a 40 x 40 lid with a 2 mm margin all round


@pytest.fixture()
def win():
    """A window that starts at the values these tests read, whatever another test left behind."""
    from volura.app import MainWindow
    w = MainWindow()
    s = w.settings
    s.face_texture_pattern = "knurl"
    s.face_texture_pitch = 2.0
    s.face_texture_depth = 0.6
    s.face_texture_angle = 0.0
    s.face_texture_margin = 2.0
    s.face_texture_mode = "cut"
    w.doc.dirty = False
    QCoreApplication.processEvents()
    yield w
    w.doc.dirty = False
    w.close()


# ------------------------------------------------------------------ the parts and the faces

def box(doc, size=(40.0, 40.0, 10.0), name="Box", color="#cccccc"):
    """A closed box of `size` mm with its corner in the origin, as its own group."""
    return ops.group_from_manifold(doc, mf.Manifold.cube(size), color, name)


def face_of(g, n):
    """The id of the face of `g` whose outward normal points along `n`."""
    n = np.asarray(n, dtype=float)
    for fid, face in g.ents.F.items():
        if np.allclose(np.asarray(face.normal, dtype=float), n, atol=1e-6):
            return fid
    raise AssertionError(f"no face pointing along {n}")


def volume(g):
    return g.ents.to_manifold().volume()


def vertices(g):
    """The vertices of a group in a fixed order, so undo can be compared."""
    P = np.array(list(g.ents.V.values()), dtype=float)
    return P[np.lexsort(P.T)]


def colors_in_plane(g, n, at):
    """The colors of the faces of `g` that lie in the plane through `at` and look along `n`."""
    n = np.asarray(n, dtype=float)
    at = np.asarray(at, dtype=float)
    out = []
    for f in g.ents.F.values():
        if not np.allclose(np.asarray(f.normal, dtype=float), n, atol=1e-6):
            continue
        p = np.array([g.ents.V[v] for loop in f.loops for v in loop], dtype=float)
        if np.abs((p - at) @ n).max() < 1e-6:
            out.append(f.color)
    return out


# ------------------------------------------------------------------ the pattern on the face

def test_a_knurl_cut_stays_one_closed_part_that_lost_a_plausible_amount():
    doc = Document()
    g = box(doc)
    top = face_of(g, (0.0, 0.0, 1.0))
    before = volume(g)
    g.ents = face_texture.textured(g, top, KNURL)
    res = g.ents.to_manifold()
    assert res.status() == mf.Error.NoError, "the part is no longer a valid volume"
    assert len(res.decompose()) == 1, "the knurl broke the part in pieces"
    drop = before - res.volume()
    assert 0.05 * TEXTURED_AREA * KNURL.depth < drop < 0.6 * TEXTURED_AREA * KNURL.depth, \
        f"the knurl took {drop} mm3 off, which is not a plausible cut"
    lo, hi = g.ents.bbox()
    assert np.allclose(lo, (0.0, 0.0, 0.0)) and np.allclose(hi, (40.0, 40.0, 10.0)), \
        "a cut texture changed the bounding box"


def test_the_margin_band_of_the_face_stays_untouched():
    doc = Document()
    g = box(doc)
    top = face_of(g, (0.0, 0.0, 1.0))
    part = g.ents.to_manifold()
    g.ents = face_texture.textured(g, top, KNURL)
    # a thin frame inside the edge of the lid: the margin band must be full material
    band = (mf.Manifold.cube((40.0, 40.0, 0.2)).translate((0.0, 0.0, 9.8))
            - mf.Manifold.cube((36.2, 36.2, 0.4)).translate((1.9, 1.9, 9.7)))
    cut = part - g.ents.to_manifold()
    assert (cut ^ band).volume() == pytest.approx(0.0, abs=1e-6), \
        "the texture reached into the margin band"


def test_ribs_raise_grows_the_part_by_the_depth_along_the_normal_only():
    doc = Document()
    g = box(doc)
    top = face_of(g, (0.0, 0.0, 1.0))
    spec = face_texture.Spec(pattern="ribs", mode="raise", depth=0.6)
    g.ents = face_texture.textured(g, top, spec)
    res = g.ents.to_manifold()
    assert res.status() == mf.Error.NoError
    lo, hi = g.ents.bbox()
    assert np.allclose(lo, (0.0, 0.0, 0.0)), "the ribs cut into the part"
    assert hi[2] == pytest.approx(10.6), "the ribs do not stand 0.6 mm above the lid"
    assert np.allclose(hi[:2], (40.0, 40.0)), "the ribs grew sideways"


def test_the_dimples_land_on_the_hex_grid():
    doc = Document()
    g = box(doc)
    top = face_of(g, (0.0, 0.0, 1.0))
    spec = face_texture.Spec(pattern="dimples", pitch=4.0)
    centers = face_texture.dimple_centers(g.ents, top, spec)
    # one dimple per hexagonal cell of the grid over the inset of the face
    cell = 4.0 * 4.0 * np.sqrt(3.0) / 2.0
    estimate = TEXTURED_AREA / cell
    assert abs(len(centers) - estimate) <= 0.1 * estimate, \
        f"{len(centers)} dimples where the grid asks for about {estimate:.0f}"
    g.ents = face_texture.textured(g, top, spec)
    assert g.ents.to_manifold().status() == mf.Error.NoError
    assert volume(g) < 40.0 * 40.0 * 10.0, "the dimples cut nothing"


def test_a_vertical_face_carries_the_pattern_along_its_reading_direction():
    doc = Document()
    g = box(doc, (60.0, 40.0, 10.0))
    front = face_of(g, (0.0, -1.0, 0.0))
    part = g.ents.to_manifold()
    g.ents = face_texture.textured(g, front, face_texture.Spec(pattern="ribs", pitch=3.0))
    res = g.ents.to_manifold()
    assert res.status() == mf.Error.NoError
    dropped = part - res
    assert dropped.volume() > 0.0, "the ribs cut nothing on the wall"
    v = np.asarray(dropped.to_mesh64().vert_properties, dtype=float)[:, :3]
    ext = v.max(axis=0) - v.min(axis=0)
    # the reading direction of the front of a 60 x 10 wall is along its long edge, x
    assert ext[0] > ext[2], "the ribs at angle 0 do not run along the long edge"
    assert ext[1] < 1.0, "the grooves stand deeper than they are deep"


# ------------------------------------------------------------------ what is refused

def test_a_face_too_small_for_the_margin_is_refused():
    doc = Document()
    g = box(doc, (30.0, 30.0, 6.0))
    top = face_of(g, (0.0, 0.0, 1.0))
    before = volume(g)
    with pytest.raises(ValueError) as exc:
        face_texture.textured(g, top, face_texture.Spec(margin=20.0))
    assert "margin" in str(exc.value)
    assert volume(g) == pytest.approx(before), "the part was cut anyway"


def test_a_pitch_under_twice_the_depth_of_the_grooves_is_refused():
    doc = Document()
    g = box(doc)
    top = face_of(g, (0.0, 0.0, 1.0))
    before = volume(g)
    for pattern in ("knurl", "ribs"):
        with pytest.raises(ValueError) as exc:
            face_texture.textured(g, top, face_texture.Spec(pattern=pattern,
                                                            pitch=3.0, depth=2.0))
        assert "pitch" in str(exc.value)
    assert volume(g) == pytest.approx(before), "the part was cut anyway"


def test_a_face_too_large_for_the_pitch_is_refused():
    doc = Document()
    g = box(doc, (25000.0, 10.0, 10.0))
    top = face_of(g, (0.0, 0.0, 1.0))
    before = volume(g)
    # ribs across the long edge at 1 mm apart: more than the limit of features
    spec = face_texture.Spec(pattern="ribs", pitch=1.0, depth=0.2, margin=0.0, angle=90.0)
    with pytest.raises(ValueError) as exc:
        face_texture.textured(g, top, spec)
    assert "too large" in str(exc.value)
    assert volume(g) == pytest.approx(before), "the part was cut anyway"


def test_a_face_with_a_hole_keeps_its_margin_around_the_hole():
    doc = Document()
    g = box(doc, (40.0, 40.0, 6.0))
    g.ents = Entities.from_manifold(g.ents.to_manifold() - mf.Manifold.cylinder(
        20.0, 4.0, 4.0, 40).translate((10.0, 20.0, -5.0)))
    top = face_of(g, (0.0, 0.0, 1.0))
    part = g.ents.to_manifold()
    g.ents = face_texture.textured(g, top, face_texture.Spec(pitch=3.0, depth=0.5))
    res = g.ents.to_manifold()
    assert res.status() == mf.Error.NoError and len(res.decompose()) == 1
    # a ring around the hole, inside the margin the texture keeps round it: full material
    ring = (mf.Manifold.cylinder(6.0, 6.0, 6.0, 40).translate((10.0, 20.0, 0.0))
            - mf.Manifold.cylinder(6.4, 4.05, 4.05, 40).translate((10.0, 20.0, -0.2)))
    assert ((part - res) ^ ring).volume() == pytest.approx(0.0, abs=1e-6), \
        "the texture reached into the margin around the hole"


def test_a_pattern_that_is_not_a_pattern_is_refused():
    doc = Document()
    g = box(doc)
    top = face_of(g, (0.0, 0.0, 1.0))
    with pytest.raises(ValueError) as exc:
        face_texture.textured(g, top, face_texture.Spec(pattern="waves"))
    assert "pattern" in str(exc.value)


# ------------------------------------------------------------------ the colors

def test_a_painted_face_elsewhere_keeps_its_paint():
    doc = Document()
    g = box(doc)
    g.ents.set_face_color(face_of(g, (0.0, -1.0, 0.0)), GREEN)
    top = face_of(g, (0.0, 0.0, 1.0))
    g.ents = face_texture.textured(g, top, KNURL)
    assert colors_in_plane(g, (0.0, -1.0, 0.0), (20.0, 0.0, 5.0)) == [GREEN], \
        "the painted wall lost its paint through the boolean"
    tops = [f.color for f in g.ents.F.values()
            if np.allclose(f.normal, (0.0, 0.0, 1.0), atol=1e-6)]
    assert all(c is None for c in tops), "a cut texture painted faces of its own"


# ------------------------------------------------------------------ the command in the window

def pump_until(predicate, timeout_ms=20000):
    """Spin the event loop until `predicate()` holds or the time is up; returns its value."""
    deadline = time.monotonic() + timeout_ms / 1000.0
    while not predicate() and time.monotonic() < deadline:
        _app.processEvents()
        time.sleep(0.005)
    return predicate()


def clean(text):
    return text.replace("&", "").replace("…", "")


def submenu(win, title):
    """The menu of the window, however deep, that carries this title."""
    for menu in win.menuBar().findChildren(QMenu):
        if clean(menu.title()) == title:
            return menu
    raise AssertionError(f"no menu named {title}")


def select_face(win, g, fid):
    win.doc.set_selection([("f", g.id, fid)])
    win.doc.notify()


def test_the_action_asks_for_one_flat_face(win):
    g = box(win.doc)
    top = face_of(g, (0.0, 0.0, 1.0))
    win.doc.set_selection([])
    win.doc.notify()
    assert not win.a_face_texture.isEnabled(), "the action is on without a face"
    assert win.face_texture_dialog() is None
    assert "flat face" in win.hint.text()
    select_face(win, g, top)
    assert win.a_face_texture.isEnabled(), "one flat face is what the action asks for"
    other = box(win.doc, (20.0, 20.0, 5.0), "Other")
    win.doc.selection.append(("f", other.id, face_of(other, (0.0, 0.0, 1.0))))
    win.doc.notify()
    assert not win.a_face_texture.isEnabled(), "two faces do not say which one was meant"
    modify = submenu(win, MODIFY)
    labels = [a.text().replace("&", "") for a in modify.actions() if not a.isSeparator()]
    assert "Texture on Face…" in labels, labels


def test_cutting_a_texture_is_one_undo_step_that_keeps_the_part(win):
    g = box(win.doc, name="Lid", color="#3aa655")
    g.meta["note"] = "kept"
    top = face_of(g, (0.0, 0.0, 1.0))
    select_face(win, g, top)
    before, old = volume(g), vertices(g)
    assert win._apply_face_texture(g, top, KNURL) is g
    assert pump_until(lambda: volume(g) < before), "nothing was cut into the lid"
    assert (g.name, g.color, g.meta["note"]) == ("Lid", "#3aa655", "kept")
    assert win.doc.selection == [("g", g.id, g.id)], "the part is not selected again"
    assert "cut in Lid" in win.hint.text(), win.hint.text()
    win.undo()
    assert volume(g) == pytest.approx(before)
    assert np.allclose(vertices(g), old), "one undo did not bring the lid back as it was"


def test_the_dialog_previews_over_the_model_and_clears_it_again(win):
    g = box(win.doc)
    top = face_of(g, (0.0, 0.0, 1.0))
    select_face(win, g, top)
    dlg = FaceTextureDialog(win, g, top)
    assert win.view.overlay_solid is not None, "the model shows nothing of the texture"
    assert win.view.overlay_solid[1] == ENGRAVED_COLOR, "a cut is not blue"
    dlg.mode.setCurrentIndex(dlg.mode.findData("raise"))
    assert win.view.overlay_solid[1] == RAISED_COLOR
    assert win.view.overlay_solid[0].bbox[1][2] == pytest.approx(10.0 + win.settings.
                                                                 face_texture_depth)
    dlg.pattern.setCurrentIndex(dlg.pattern.findData("dimples"))
    assert dlg.angle.isHidden(), "dimples have no angle"
    dlg.close()
    assert win.view.overlay_solid is None, "the ghost stayed after the dialog"


def test_the_dialog_refuses_a_pitch_under_twice_the_depth_and_says_so(win):
    g = box(win.doc)
    top = face_of(g, (0.0, 0.0, 1.0))
    win.settings.face_texture_depth = 2.0
    dlg = FaceTextureDialog(win, g, top)
    assert dlg.info.text() and "pitch" in dlg.info.text()
    assert not dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
    dlg.pitch.setValue(6.0)
    assert dlg.info.text() == "" and dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
    dlg.close()


def test_the_dialog_starts_at_the_remembered_values_and_remembers_the_new_ones(win, monkeypatch):
    s = win.settings
    s.face_texture_pattern = "ribs"
    s.face_texture_pitch = 5.5
    s.face_texture_depth = 1.1
    s.face_texture_angle = 30.0
    s.face_texture_margin = 3.0
    s.face_texture_mode = "raise"
    g = box(win.doc)
    top = face_of(g, (0.0, 0.0, 1.0))
    select_face(win, g, top)
    seen = {}

    def accept(dlg):
        seen["start"] = (str(dlg.pattern.currentData()), dlg.pitch.value(), dlg.depth.value(),
                         dlg.angle.value(), dlg.margin.value(), str(dlg.mode.currentData()))
        dlg.pitch.setValue(4.0)
        dlg.depth.setValue(0.5)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", accept)
    before = volume(g)
    assert win.face_texture_dialog() is g
    assert seen["start"] == ("ribs", pytest.approx(5.5), pytest.approx(1.1),
                             pytest.approx(30.0), pytest.approx(3.0), "raise")
    assert (s.face_texture_pattern, s.face_texture_mode) == ("ribs", "raise")
    assert s.face_texture_pitch == pytest.approx(4.0)
    assert s.face_texture_depth == pytest.approx(0.5)
    assert pump_until(lambda: volume(g) > before), "OK did not raise the texture on the part"
    assert "stands on Box" in win.hint.text(), win.hint.text()

def test_a_knurl_keeps_a_clean_topology_through_the_faces_of_the_part():
    """Two V-grooves of the same depth that cross touch in one point at the bottom; the faces
    built from that came out pinched (an extra handle or a loose sliver). The second family
    stays a hair shallower, so the part comes back as one piece without handles."""
    doc = Document()
    for pitch, angle, margin in ((2.0, 0.0, 2.0), (2.0, 45.0, 1.0), (2.5, 45.0, 2.0)):
        g = box(doc)
        top = face_of(g, (0.0, 0.0, 1.0))
        spec = face_texture.Spec(pattern="knurl", pitch=pitch, angle=angle, margin=margin)
        m = face_texture.textured(g, top, spec).to_manifold()
        assert m.genus() == 0 and len(m.decompose()) == 1, (pitch, angle, margin)
