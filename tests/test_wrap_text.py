"""Text on a curved face: wrap letters or the closed shapes of the worksheet around the side of a
cylinder or a cone of a part, raised on it or cut into it.

`wrap_text.wrapped()` reads a group and hands back new `Entities`: the side of the part is fitted to
the cylinder or cone its facets lie on, the shape is laid out as if that surface were unrolled and
then warped onto it, `depth` millimetres out of it for a raise or into it for a cut. These tests
weigh the part against what the feature promises: a cylinder is fitted as one and a cone as the
other, a flat face is refused, a raise adds exactly the ink of the letters and grows the part
outwards only, a cut takes the same off and leaves the outside where it was, the letters stand
upright on a cone instead of pinching at the narrow end, the hole of an o stays a hole, and what
cannot be printed is refused: text longer than the circumference with the largest height that would
fit, text taller than the surface, a shape with nothing closed in it. The colors go with it: a
picked color lands on the faces of the raised text and nowhere else, a face of the part that was
painted keeps its paint through the boolean, and a cut wears the color of the part. The place in the
interface is checked too: one face on the side of one round part has to be selected, the command is
one undo step and keeps the name, the color and what the part remembers, and the dialog draws its
ghost over the model, says what does not fit and remembers its values.

Run with:  python -m pytest tests/test_wrap_text.py
"""
import math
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
from volura import fonts, ops, wrap_text  # noqa: E402
from volura.model import Document  # noqa: E402
from volura.part_dialogs import ENGRAVED_COLOR, RAISED_COLOR, WrapTextDialog  # noqa: E402
from volura.vector2d import VPath  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

ACTION = "Text on Curved Face…"
MODIFY = "Modify"
TEXT = dict(text="ab", height=8.0)
RED, GREEN, GREY = "#d23b3b", "#3aa655", "#cccccc"


def need_fonts():
    if not fonts.has_fonts():
        pytest.skip("this system has no fonts, so there are no letters to test")


@pytest.fixture()
def win():
    """A window that starts at the values these tests read, whatever another test left behind."""
    from volura.app import MainWindow
    w = MainWindow()
    s = w.settings
    s.wrap_text_source = "text"
    s.wrap_text_mode = "raise"
    s.wrap_text_depth = 0.8
    s.wrap_text_angle = 0.0
    s.wrap_text_offset = 0.0
    s.wrap_text_color = ""
    s.text3d_text = "ab"
    s.text3d_family = ""
    s.text3d_height = 8.0
    s.text3d_bold = False
    w.doc.dirty = False
    QCoreApplication.processEvents()
    yield w
    w.doc.dirty = False
    w.close()


# ------------------------------------------------------------------ the parts and the faces

def cylinder(doc, height=40.0, radius=20.0, segments=64, name="Cup", color=GREY):
    """A closed cylinder of `height` mm and `radius` mm, standing on z = 0, as its own group."""
    return ops.group_from_manifold(doc, mf.Manifold.cylinder(height, radius, radius, segments),
                                   color, name)


def cone(doc, height=40.0, r_bottom=20.0, r_top=10.0, segments=64, name="Funnel", color=GREY):
    """A closed cone frustum, wide at the bottom and narrow at the top, standing on z = 0."""
    return ops.group_from_manifold(doc, mf.Manifold.cylinder(height, r_bottom, r_top, segments),
                                   color, name)


def box(doc, size=(40.0, 40.0, 10.0), name="Box", color=GREY):
    """A closed box of `size` mm with its corner in the origin, as its own group."""
    return ops.group_from_manifold(doc, mf.Manifold.cube(size), color, name)


def side_face(g):
    """The id of a face of `g` on the side of the part: one whose normal is not a cap."""
    for fid, face in sorted(g.ents.F.items()):
        if abs(float(np.asarray(face.normal, dtype=float)[2])) < 0.5:
            return fid
    raise AssertionError("no face on the side of the part")


def cap_face(g, up=True):
    """The id of the cap of `g` that looks up or down."""
    want = 1.0 if up else -1.0
    for fid, face in sorted(g.ents.F.items()):
        if float(np.asarray(face.normal, dtype=float)[2]) * want > 0.999:
            return fid
    raise AssertionError("no cap face")


def square_path(side=10.0, src=1):
    """A closed square of the worksheet, centred on the origin, as the selection hands it over."""
    h = side / 2.0
    return VPath(np.array([[-h, -h], [h, -h], [h, h], [-h, h]], dtype=float), True,
                 rule="nonzero", src=src)


def open_line(src=1):
    """An open line of the worksheet: two points, no area to wrap."""
    return VPath(np.array([[0.0, 0.0], [10.0, 0.0]], dtype=float), False, rule="nonzero", src=src)


def volume(g):
    return g.ents.to_manifold().volume()


def vertices(g):
    """The vertices of a group in a fixed order, so undo can be compared."""
    P = np.array(list(g.ents.V.values()), dtype=float)
    return P[np.lexsort(P.T)]


def ink_of(man):
    """The corners of a shape as (n, 3) millimetres."""
    return np.asarray(man.to_mesh64().vert_properties, dtype=float)[:, :3]


def radius_of(man):
    """How far every corner of a shape stands from the z axis."""
    return np.linalg.norm(ink_of(man)[:, :2], axis=1)


def radial_unit(surf, p):
    """The direction a point stands out from the axis of `surf`, as a unit vector."""
    d = np.asarray(p, dtype=float) - surf.point
    d = d - float(d @ surf.axis) * surf.axis
    return d / np.linalg.norm(d)


def centroid(man):
    return ink_of(man).mean(axis=0)


def centroid_z(g, f):
    """How high the middle of a face of `g` stands: the height of the points its loops walk."""
    return float(np.mean([g.ents.V[v][2] for loop in f.loops for v in loop]))


def cap_colors(g, up=True):
    """The colors of the faces of the cap of `g` that looks up or down, found by where they stand.

    The walls of a horizontal stroke of a letter point up and down too, so which way a face looks is
    not enough to follow a cap through the boolean; the height of the face says it.
    """
    z_want = ink_of(g.ents.to_manifold())[:, 2].max() if up else ink_of(g.ents.to_manifold())[:, 2].min()
    out = []
    for f in g.ents.F.values():
        if float(np.asarray(f.normal, dtype=float)[2]) * (1.0 if up else -1.0) < 0.999:
            continue
        if abs(centroid_z(g, f) - z_want) < 1e-6:
            out.append(f.color)
    return out


def clean(text):
    return text.replace("&", "").replace("…", "")


def menu_labels(menu):
    return [a.text().replace("&", "") for a in menu.actions() if not a.isSeparator()]


def submenu(win, title):
    """The menu of the window, however deep, that carries this title."""
    for menu in win.menuBar().findChildren(QMenu):
        if clean(menu.title()) == title:
            return menu
    raise AssertionError(f"no menu named {title}")


def select_face(win, g, fid):
    win.doc.set_selection([("f", g.id, fid)])
    win.doc.notify()


def pump_until(predicate, timeout_ms=20000):
    """Spin the event loop until `predicate()` holds or the time is up; returns its value."""
    deadline = time.monotonic() + timeout_ms / 1000.0
    while not predicate() and time.monotonic() < deadline:
        _app.processEvents()
        time.sleep(0.005)
    return predicate()


# ------------------------------------------------------------------ the surface that is fitted

def test_a_cylinder_is_fitted_as_one_cylinder():
    doc = Document()
    g = cylinder(doc, height=40.0, radius=20.0, segments=64)
    surf = wrap_text.fit_surface(g.ents, side_face(g))
    assert surf.kind == "cylinder"
    assert surf.radius == pytest.approx(20.0, abs=0.05), "the side of a 20 mm cylinder is not 20 mm"
    assert surf.axis @ np.array([0.0, 0.0, 1.0]) > 0.999, "the axis does not stand up"
    assert surf.full, "a whole side was read as a partial one"


def test_a_cone_is_fitted_as_one_cone():
    doc = Document()
    g = cone(doc, height=40.0, r_bottom=20.0, r_top=10.0, segments=64)
    surf = wrap_text.fit_surface(g.ents, side_face(g))
    assert surf.kind == "cone"
    assert surf.half_angle == pytest.approx(math.atan(0.25), abs=0.02), \
        "a cone from r20 to r10 over 40 mm has a half angle of atan(0.25)"
    assert surf.apex[2] == pytest.approx(80.0, abs=1.0), "the apex is nowhere near where it is"
    assert surf.radius_at(0.0) > surf.radius_at(40.0), "the cone does not narrow upwards"


def test_a_flat_face_is_no_side_of_a_round_part():
    doc = Document()
    g = box(doc)
    top = cap_face(g)
    assert not wrap_text.curved(g.ents, top), "the lid of a box is curved?"
    with pytest.raises(ValueError) as exc:
        wrap_text.fit_surface(g.ents, top)
    assert "cylinder or cone" in str(exc.value)


def test_a_face_that_is_gone_is_not_a_face():
    doc = Document()
    g = cylinder(doc)
    assert not wrap_text.curved(g.ents, 10 ** 6)
    with pytest.raises(ValueError):
        wrap_text.fit_surface(g.ents, 10 ** 6)


# ------------------------------------------------------------------ the shape on the surface

def test_a_raise_adds_the_ink_of_the_letters_and_grows_the_part_outwards():
    need_fonts()
    doc = Document()
    g = cylinder(doc)
    fid = side_face(g)
    surf = wrap_text.fit_surface(g.ents, fid)
    spec = wrap_text.Spec(**TEXT, depth=1.0)
    before = volume(g)
    g.ents = wrap_text.wrapped(g, fid, spec)
    assert volume(g) > before, "the letters did not add anything"
    assert g.ents.to_manifold().status() == mf.Error.NoError
    assert radius_of(g.ents.to_manifold()).max() == pytest.approx(surf.radius + 1.0, abs=0.05), \
        "the text does not stand 1 mm out of the surface"


def test_a_cut_takes_the_ink_off_and_leaves_the_outside_where_it_was():
    need_fonts()
    doc = Document()
    g = cylinder(doc)
    fid = side_face(g)
    surf = wrap_text.fit_surface(g.ents, fid)
    out_before = radius_of(g.ents.to_manifold()).max()
    spec = wrap_text.Spec(**TEXT, depth=1.0, mode="cut")
    before = volume(g)
    g.ents = wrap_text.wrapped(g, fid, spec)
    assert volume(g) < before, "the letters did not take anything off"
    assert g.ents.to_manifold().status() == mf.Error.NoError
    assert radius_of(g.ents.to_manifold()).max() == pytest.approx(out_before, abs=0.05), \
        "the cut grew the part outwards"
    # the floor of the pocket stands a depth in under the surface, in the band the text covers
    band = ink_of(g.ents.to_manifold())
    z_lo, z_hi = band[:, 2].min(), band[:, 2].max()
    mid = 0.5 * (surf.lo + surf.hi)
    side = band[(band[:, 2] > mid - 8.0) & (band[:, 2] < mid + 8.0)]
    assert np.linalg.norm(side[:, :2], axis=1).min() == pytest.approx(surf.radius - 1.0, abs=0.05), \
        "the pocket does not go 1 mm into the surface"
    assert z_lo < mid < z_hi


def test_the_letters_stand_upright_on_a_cone_instead_of_pinching():
    doc = Document()
    g = cone(doc)
    fid = side_face(g)
    surf = wrap_text.fit_surface(g.ents, fid)
    # a vertical stroke (x = 0) at two heights stands on one radial line: the letter does not shear
    # sideways as it climbs the cone, which is what keeping its width at the local radius buys
    assert np.allclose(radial_unit(surf, surf.map(0.0, 8.0, 0.0)),
                       radial_unit(surf, surf.map(0.0, -8.0, 0.0)), atol=1e-6)
    # and the stroke really is narrower at the top of the cone than at the bottom
    assert surf.radius_at(28.0) < surf.radius_at(12.0)


def test_a_cone_carries_a_raised_word_as_a_solid():
    need_fonts()
    doc = Document()
    g = cone(doc)
    fid = side_face(g)
    before = volume(g)
    g.ents = wrap_text.wrapped(g, fid, wrap_text.Spec(**TEXT, depth=0.8))
    assert volume(g) > before
    assert g.ents.to_manifold().status() == mf.Error.NoError


def test_the_hole_of_a_letter_stays_a_hole():
    need_fonts()
    doc = Document()
    g = cylinder(doc)
    fid = side_face(g)
    ghost = wrap_text.preview(g, fid, wrap_text.Spec(text="o", height=8.0, depth=0.8))
    assert ghost.genus() == 1, "the o did not come out as a ring"


def test_the_angle_turns_the_text_around_the_axis():
    doc = Document()
    g = cylinder(doc)
    fid = side_face(g)
    surf = wrap_text.fit_surface(g.ents, fid)
    sheet = (square_path(),)
    here = wrap_text.slab(surf, wrap_text.Spec(source="sheet", sheet=sheet, depth=1.0, angle=0.0))
    there = wrap_text.slab(surf, wrap_text.Spec(source="sheet", sheet=sheet, depth=1.0, angle=90.0))

    def angle_of(man):
        c = centroid(man) - surf.point
        c = c - float(c @ surf.axis) * surf.axis
        return math.atan2(float(c @ surf.e2), float(c @ surf.e1))

    delta = (angle_of(there) - angle_of(here) + math.pi) % (2.0 * math.pi) - math.pi
    assert delta == pytest.approx(math.pi / 2.0, abs=0.05), "the text did not turn a quarter turn"


def test_the_offset_moves_the_text_along_the_axis():
    doc = Document()
    g = cylinder(doc)
    fid = side_face(g)
    surf = wrap_text.fit_surface(g.ents, fid)
    sheet = (square_path(),)
    here = wrap_text.slab(surf, wrap_text.Spec(source="sheet", sheet=sheet, depth=1.0, offset=0.0))
    there = wrap_text.slab(surf, wrap_text.Spec(source="sheet", sheet=sheet, depth=1.0, offset=5.0))
    assert centroid(there)[2] - centroid(here)[2] == pytest.approx(5.0, abs=0.05), \
        "the text did not move 5 mm along the axis"


def test_the_depth_stays_within_what_prints():
    doc = Document()
    g = cylinder(doc)
    fid = side_face(g)
    surf = wrap_text.fit_surface(g.ents, fid)
    sheet = (square_path(),)
    shallow = wrap_text.slab(surf, wrap_text.Spec(source="sheet", sheet=sheet, depth=-5.0))
    deep = wrap_text.slab(surf, wrap_text.Spec(source="sheet", sheet=sheet, depth=10 ** 6))
    assert radius_of(shallow).max() == pytest.approx(surf.radius + wrap_text.DEPTH_MIN, abs=0.05)
    assert radius_of(deep).max() == pytest.approx(surf.radius + wrap_text.DEPTH_MAX, abs=0.05)


# ------------------------------------------------------------------ the shapes of the worksheet

def test_the_closed_shapes_of_the_worksheet_wrap_too():
    doc = Document()
    g = cylinder(doc)
    fid = side_face(g)
    before = volume(g)
    g.ents = wrap_text.wrapped(g, fid, wrap_text.Spec(source="sheet", sheet=(square_path(12.0),),
                                                      depth=1.0))
    assert volume(g) > before
    assert g.ents.to_manifold().status() == mf.Error.NoError


def test_a_worksheet_selection_with_nothing_closed_is_refused():
    doc = Document()
    g = cylinder(doc)
    fid = side_face(g)
    for sheet in ((), (open_line(),)):
        with pytest.raises(ValueError) as exc:
            wrap_text.wrapped(g, fid, wrap_text.Spec(source="sheet", sheet=sheet, depth=1.0))
        assert "closed shapes" in str(exc.value), f"{sheet}: {exc.value}"


# ------------------------------------------------------------------ what is refused

def test_text_that_is_too_long_is_refused_with_the_height_that_fits():
    need_fonts()
    doc = Document()
    g = cylinder(doc, height=40.0, radius=6.0, segments=64)     # a circumference of 37.7 mm
    fid = side_face(g)
    before = volume(g)
    with pytest.raises(ValueError) as exc:
        wrap_text.wrapped(g, fid, wrap_text.Spec(text="MMMMMMMMMMMM", height=12.0, depth=1.0))
    assert "too long" in str(exc.value) and "fits is" in str(exc.value)
    assert volume(g) == pytest.approx(before), "the part was wrapped anyway"


def test_text_that_is_taller_than_the_surface_is_refused():
    need_fonts()
    doc = Document()
    g = cylinder(doc, height=10.0, radius=20.0, segments=64)    # a side of 10 mm
    fid = side_face(g)
    before = volume(g)
    with pytest.raises(ValueError) as exc:
        wrap_text.wrapped(g, fid, wrap_text.Spec(text="ab", height=20.0, depth=1.0))
    assert "taller" in str(exc.value)
    assert volume(g) == pytest.approx(before)


def test_text_that_draws_nothing_is_refused():
    need_fonts()
    doc = Document()
    g = cylinder(doc)
    fid = side_face(g)
    with pytest.raises(ValueError) as exc:
        wrap_text.cross_section(wrap_text.Spec(text=""))
    assert "text" in str(exc.value).lower(), exc.value


def test_a_source_that_is_not_known_is_refused():
    doc = Document()
    g = cylinder(doc)
    fid = side_face(g)
    with pytest.raises(ValueError) as exc:
        wrap_text.cross_section(wrap_text.Spec(source="strange"))
    assert "strange" in str(exc.value)


# ------------------------------------------------------------------ the colors of the text

def test_a_picked_color_lands_on_the_text_and_nowhere_else():
    need_fonts()
    doc = Document()
    g = cylinder(doc, color=GREY)
    fid = side_face(g)
    g.ents = wrap_text.wrapped(g, fid, wrap_text.Spec(**TEXT, depth=1.0, color=RED))
    colors = [f.color for f in g.ents.F.values()]
    assert RED in colors, "the text did not wear the picked color"
    assert all(c in (RED, None) for c in colors), "a face wears a color that is not the text's"
    caps = cap_colors(g, up=True)
    assert caps and all(c is None for c in caps), "the cap is no text but wears a color"


def test_a_cut_wears_the_color_of_the_part_it_is_cut_in():
    need_fonts()
    doc = Document()
    g = cylinder(doc, color=GREY)
    fid = side_face(g)
    g.ents = wrap_text.wrapped(g, fid, wrap_text.Spec(**TEXT, depth=1.0, mode="cut", color=RED))
    assert [c for c in (f.color for f in g.ents.F.values()) if c is not None] == [], \
        "a pocket is the material of the part, whatever was picked for a raise"


def test_a_painted_cap_keeps_its_paint_after_the_text_is_wrapped():
    need_fonts()
    doc = Document()
    g = cylinder(doc, color=GREY)
    for fid, face in g.ents.F.items():          # the whole top cap, however it is split
        if float(np.asarray(face.normal, dtype=float)[2]) > 0.999:
            g.ents.set_face_color(fid, GREEN)
    fid = side_face(g)
    g.ents = wrap_text.wrapped(g, fid, wrap_text.Spec(**TEXT, depth=1.0))
    caps = cap_colors(g, up=True)
    assert caps and all(c == GREEN for c in caps), caps


def test_a_text_in_the_color_of_the_part_wears_no_color_of_its_own():
    need_fonts()
    doc = Document()
    g = cylinder(doc, color="#CCCCCC")           # the same color, written another way
    fid = side_face(g)
    g.ents = wrap_text.wrapped(g, fid, wrap_text.Spec(**TEXT, depth=1.0, color=GREY))
    assert all(f.color is None for f in g.ents.F.values()), \
        "a text in the color of the part pins that color on its faces"


def test_a_part_without_a_color_of_its_own_still_gives_the_text_the_picked_one():
    need_fonts()
    doc = Document()
    g = cylinder(doc)
    g.color = None
    fid = side_face(g)
    g.ents = wrap_text.wrapped(g, fid, wrap_text.Spec(**TEXT, depth=1.0, color=RED))
    assert any(f.color == RED for f in g.ents.F.values()), "the picked color was thrown away"


# ------------------------------------------------------------------ the command in the window

def test_the_command_wants_one_face_on_the_side_of_one_round_part(win):
    need_fonts()
    g = cylinder(win.doc)
    fid = side_face(g)
    win.doc.selection = []
    assert win.wrap_text_dialog() is None
    assert "cylinder or cone" in win.hint.text()
    win.doc.set_selection([("g", g.id, g.id)])
    assert win.wrap_text_dialog() is None, "a whole group is not a face"
    flat = box(win.doc, (20.0, 20.0, 5.0), "Flat")
    select_face(win, flat, cap_face(flat))
    assert win.wrap_text_dialog() is None, "a flat face is no side of a round part"
    select_face(win, g, fid)
    win.doc.selection.append(("f", flat.id, cap_face(flat)))
    assert win.wrap_text_dialog() is None, "two faces do not say which one was meant"


def test_a_locked_part_is_left_alone(win):
    need_fonts()
    g = cylinder(win.doc)
    g.locked = True
    before = volume(g)
    select_face(win, g, side_face(g))
    assert win.wrap_text_dialog() is None
    assert "locked" in win.hint.text().lower()
    assert volume(g) == pytest.approx(before)


def test_the_action_is_under_tools_modify_and_only_for_a_round_side(win):
    need_fonts()
    modify = submenu(win, MODIFY)
    assert any(a.menu() is modify for a in submenu(win, "Tools").actions()), \
        "Modify does not sit under Tools"
    assert ACTION in menu_labels(modify), menu_labels(modify)
    assert win._menu_modes[id(modify.menuAction())][1] == "3d", \
        "wrapping a part is no worksheet work"
    assert "round part" in win.a_wrap_text.toolTip()
    g = cylinder(win.doc)
    win.doc.set_selection([("f", g.id, side_face(g))])
    win.doc.notify()
    assert win.a_wrap_text.isEnabled(), "a facet of a cylinder should let the command run"
    flat = box(win.doc, (20.0, 20.0, 5.0), "Flat")
    select_face(win, flat, cap_face(flat))
    assert not win.a_wrap_text.isEnabled(), "a flat face should not let the command run"


def test_wrapping_a_text_on_a_round_side_is_one_undo_step_that_keeps_the_part(win):
    need_fonts()
    g = cylinder(win.doc, name="Cup", color=GREEN)
    g.meta["note"] = "kept"
    fid = side_face(g)
    select_face(win, g, fid)
    before, old = volume(g), vertices(g)
    assert win._apply_wrap_text(g, fid, wrap_text.Spec(**TEXT, depth=0.8)) is g
    assert pump_until(lambda: volume(g) > before), "nothing appeared on the side"
    assert (g.name, g.color, g.meta["note"]) == ("Cup", GREEN, "kept")
    assert win.doc.selection == [("g", g.id, g.id)], "the part is not selected again"
    assert "raised on Cup" in win.hint.text(), win.hint.text()
    win.undo()
    assert volume(g) == pytest.approx(before)
    assert np.allclose(vertices(g), old), "one undo did not bring the side back as it was"


def test_text_that_does_not_fit_leaves_the_part_as_it_was(win):
    need_fonts()
    g = cylinder(win.doc, height=10.0, radius=20.0, segments=64)
    fid = side_face(g)
    select_face(win, g, fid)
    before, old = volume(g), vertices(g)
    win._apply_wrap_text(g, fid, wrap_text.Spec(text="ab", height=20.0, depth=0.8))
    assert pump_until(lambda: "taller" in win.hint.text()), win.hint.text()
    assert volume(g) == pytest.approx(before)
    assert np.allclose(vertices(g), old)
    assert not win.doc.undo_stack, "a refusal should not cost an undo step"


# ------------------------------------------------------------------ the dialog

def test_the_dialog_draws_its_ghost_over_the_model_and_takes_it_away(win):
    need_fonts()
    g = cylinder(win.doc)
    fid = side_face(g)
    select_face(win, g, fid)
    dlg = WrapTextDialog(win, g, fid)
    assert win.view.overlay_solid is not None, "the model shows nothing of what will be made"
    assert win.view.overlay_solid[1] == RAISED_COLOR
    dlg.mode.setCurrentIndex(dlg.mode.findData("cut"))
    assert win.view.overlay_solid[1] == ENGRAVED_COLOR
    dlg.close()
    assert win.view.overlay_solid is None, "the ghost stayed after the dialog"


def test_the_field_of_the_depth_is_called_relief_for_a_raise_and_depth_for_a_cut(win):
    need_fonts()
    g = cylinder(win.doc)
    fid = side_face(g)
    dlg = WrapTextDialog(win, g, fid)
    assert clean(dlg.layout().labelForField(dlg.depth).text()) == "Relief"
    assert not dlg.color.isHidden(), "a raise has a color to pick"
    dlg.mode.setCurrentIndex(dlg.mode.findData("cut"))
    assert clean(dlg.layout().labelForField(dlg.depth).text()) == "Depth"
    assert dlg.color.isHidden(), "a cut wears the color of the part, so nothing to pick"
    dlg.close()


def test_the_color_of_the_text_starts_at_the_color_of_the_part(win):
    need_fonts()
    g = cylinder(win.doc, color=GREY)
    fid = side_face(g)
    dlg = WrapTextDialog(win, g, fid)
    assert dlg.spec().color == GREY, "the text starts out wearing the color of the part"
    dlg.close()


def test_the_picked_color_of_the_text_is_remembered(win, monkeypatch):
    need_fonts()
    g = cylinder(win.doc, color=GREY)
    fid = side_face(g)
    select_face(win, g, fid)
    seen = {}

    def accept(dlg):
        seen["start"] = dlg.spec().color
        dlg.pick_color(RED)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", accept)
    assert win.wrap_text_dialog() is g
    assert seen["start"] == GREY
    assert win.settings.wrap_text_color == RED
    assert pump_until(lambda: any(f.color == RED for f in g.ents.F.values())), \
        "OK did not give the text the color that was picked"
    other = cylinder(win.doc, color=GREEN, name="Other")
    dlg = WrapTextDialog(win, other, side_face(other))
    assert dlg.spec().color == RED, "the picked color is not remembered for the next part"
    dlg.close()


def test_the_dialog_starts_at_the_remembered_values_and_remembers_the_new_ones(win, monkeypatch):
    need_fonts()
    s = win.settings
    s.wrap_text_mode = "cut"
    s.wrap_text_depth = 1.2
    s.wrap_text_angle = 30.0
    s.wrap_text_offset = 2.0
    s.text3d_text = "Hi"
    s.text3d_height = 12.0
    s.text3d_bold = True
    g = cylinder(win.doc)
    fid = side_face(g)
    select_face(win, g, fid)
    seen = {}

    def accept(dlg):
        seen["start"] = (str(dlg.mode.currentData()), dlg.depth.value(), dlg.angle.value(),
                         dlg.offset.value(), dlg.text.toPlainText(), dlg.height.value(),
                         dlg.bold.isChecked())
        dlg.mode.setCurrentIndex(dlg.mode.findData("raise"))
        dlg.depth.setValue(0.4)
        dlg.angle.setValue(-90.0)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", accept)
    before = volume(g)
    assert win.wrap_text_dialog() is g
    assert seen["start"] == ("cut", pytest.approx(1.2), pytest.approx(30.0), pytest.approx(2.0),
                             "Hi", pytest.approx(12.0), True)
    assert s.wrap_text_mode == "raise"
    assert s.wrap_text_depth == pytest.approx(0.4)
    assert s.wrap_text_angle == pytest.approx(-90.0)
    assert s.text3d_text == "Hi" and s.text3d_bold is True
    assert pump_until(lambda: volume(g) > before), "OK did not put the text on the part"
    assert "raised on Cup" in win.hint.text(), win.hint.text()