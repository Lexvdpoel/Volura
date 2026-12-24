"""Abacuses: a counting frame for the laser, cut from sheet and strung on dowels.

`volura.abacus` draws a soroban, a suanpan or a school abacus: two end posts that stand on
their feet and carry the rails in through-slots, the top rail, the bottom rail and - for a
soroban or a suanpan - the reckoning bar between them, every one with a hole for every
rod, and beads cut from the sheet as stacks of rings that slide on the rods. These tests
measure the beads and the room of their decks, the holes and the rods they sit on, the
profile of a ring, the parts in 3D, the layout on the worksheet, what the abacus refuses,
and the command end to end: the dialog, the parts on the worksheet in one undo step and
the settings that come back.

Run with:  python -m pytest tests/test_abacus.py
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import (QApplication, QDialog, QDialogButtonBox,  # noqa: E402
                               QMenu)

import volura.app as app_module  # noqa: E402
from volura import abacus, boxgen  # noqa: E402
from volura.sheet_dialogs import AbacusDialog, _mm1  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

KIND = "soroban"
RODS = 13
T = 3.0
FIT = 0.1
ROD = 4.0
BEAD = 18.0
LAYERS = 3
RAIL_H = 12.0
PITCH = BEAD + 4.0
#: the rods of the default abacus, on their pitch and centred in the rails
XS = [(i - 0.5 * (RODS - 1)) * PITCH for i in range(RODS)]


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()            # handle the deferred initial view now
    w.resize(900, 600)
    w.settings.abacus_kind = KIND
    w.settings.abacus_rods = RODS
    w.settings.abacus_base = 10
    w.settings.abacus_beads = 10
    w.settings.abacus_t = T
    w.settings.abacus_rod = ROD
    w.settings.abacus_bead = BEAD
    w.settings.abacus_layers = LAYERS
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


def ab(**kw):
    """The default abacus, unless a test says otherwise."""
    kw.setdefault("kind", KIND)
    kw.setdefault("rods", RODS)
    kw.setdefault("t", T)
    kw.setdefault("fit", FIT)
    kw.setdefault("rod", ROD)
    kw.setdefault("bead", BEAD)
    kw.setdefault("layers", LAYERS)
    kw.setdefault("rail_h", RAIL_H)
    return abacus.abacus(**kw)


def of_kind(made, kind):
    """The panels of one kind, in the order of the abacus."""
    return [p for p in made["panels"] if str(p.name) == kind]


def bounds(panel):
    """The box a panel covers in the world of the 3D model: its contour and its
    thickness."""
    q = np.asarray(panel.placed(), dtype=float)
    up = np.asarray(panel.matrix(), dtype=float)[:3, 2] * float(panel.thickness)
    r = np.vstack([q, q + up])
    return r.min(axis=0), r.max(axis=0)


def world(panel, pts):
    """The points of a panel in the world of the 3D model."""
    M = np.asarray(panel.matrix(), dtype=float)
    q = np.asarray(pts, dtype=float)
    return (np.column_stack([q, np.zeros(len(q)), np.ones(len(q))]) @ M.T)[:, :3]


def hole_centre(panel, hole):
    """The centre of one hole of a panel, as (x, y) in the world."""
    w = world(panel, hole)
    return float(w[:, 0].mean()), float(w[:, 1].mean())


def hole_width(hole):
    """The diameter of a round hole, from the loop that draws it."""
    q = np.asarray(hole, dtype=float)
    return float(np.ptp(q, axis=0).max())


def outline_area(loop):
    """The area of a closed loop by shoelace, without regard to its winding."""
    p = np.asarray(loop, dtype=float)
    x, y = p[:, 0], p[:, 1]
    return abs(0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))


def solid_area(loop):
    """The same loop as manifold3d fills it: equal when it does not cross itself."""
    cs = mf.CrossSection([np.ascontiguousarray(loop, dtype=float)], mf.FillRule.NonZero)
    return cs.extrude(1.0).volume()


def assert_whole_outline(loop):
    a, b = outline_area(loop), solid_area(loop)
    assert a == pytest.approx(b, rel=1e-6), \
        f"the outline crosses itself: shoelace {a:g}, filled {b:g}"
    assert a > 1e-9, "the outline bounds nothing"


def rod_xs(made):
    """The x of every rod, from the holes of the bottom rail."""
    rail = of_kind(made, abacus.PANEL_LABELS["bottom"])[0]
    return sorted(hole_centre(rail, h)[0] for h in rail.holes)


# ------------------------------------------------------------------ the beads

def test_a_soroban_counts_one_and_four_on_thirteen_rods():
    made = ab()
    assert made["beads"] == 13 * 5 == 65
    assert made["rings"] == 65 * LAYERS == 195
    assert len(made["panels"]) == 2 + 3 + 195, "two posts, three rails and every ring"
    assert len(of_kind(made, abacus.PANEL_LABELS["post"])) == 2
    assert len(of_kind(made, abacus.PANEL_LABELS["ring"])) == 195
    assert made["dowels"] == [{"diameter": ROD, "length": made["size"][2] - 2.0 * T
                               + abacus.ROD_OUT + min(abacus.ROD_OUT, T - abacus.FOOT_CLEAR),
                               "count": 13,
                               "use": "Counting rod"}]
    assert made["dowels"][0]["length"] > made["size"][2] - 2.0 * T, \
        "a rod sticks out of the frame at both ends"
    assert "65 beads of 3 rings each" in made["note"]
    w, d, h = made["size"]
    assert w == pytest.approx(RODS * PITCH + 2.0 * (T + abacus.RAIL_END))
    assert d == pytest.approx(RAIL_H + 2.0 * abacus.POST_EDGE + 2.0 * abacus.POST_FOOT)
    # the frame is tall enough for both decks, the beam between them and the room the
    # beads need to slide, and the posts reach a sheet beyond it at either end
    assert h == pytest.approx(3.0 * T + (4.0 + abacus.LOW_FREE + 1.0 + abacus.UP_FREE)
                              * LAYERS * T + 2.0 * T)


def test_a_suanpan_counts_two_and_five_and_a_school_abacus_in_its_base():
    su = abacus.abacus("suanpan")
    assert su["beads"] == 13 * 7 == 91 and su["rings"] == 91 * LAYERS == 273
    assert len(of_kind(su, abacus.PANEL_LABELS["post"])) == 2
    ten = abacus.abacus("school")
    assert ten["beads"] == 100 and ten["rings"] == 300
    assert not of_kind(ten, abacus.PANEL_LABELS["beam"]), "a school abacus has no beam"
    two = abacus.abacus("school", base=2)
    assert two["beads"] == 20, "base two counts with two beads on a rod"
    assert two["rings"] == 60
    # a soroban and a suanpan count in ten whatever the dial says
    assert abacus.abacus("soroban", base=2, beads=3)["beads"] == 65


def test_every_rail_has_a_hole_for_every_rod_on_one_line():
    made = ab()
    rails = [of_kind(made, abacus.PANEL_LABELS[k])[0]
             for k in ("bottom", "beam", "top")]
    xs = None
    for rail in rails:
        assert len(rail.holes) == RODS, "one hole per rod"
        assert all(hole_width(h) == pytest.approx(ROD + FIT, abs=0.05)
                   for h in rail.holes), "the hole is the rod with room to turn in"
        got = [hole_centre(rail, h) for h in rail.holes]
        assert all(y == pytest.approx(0.0, abs=1e-9) for _x, y in got), \
            "the holes lie on the centre line of the rail"
        if xs is None:
            xs = sorted(x for x, _y in got)
        else:
            assert sorted(x for x, _y in got) == pytest.approx(xs, abs=0.01), \
                "the rods run straight through the whole frame"
    # and the beads slide on the same rods: their hole is the rod plus its room
    ring = of_kind(made, abacus.PANEL_LABELS["ring"])[0]
    assert len(ring.holes) == 1
    assert hole_width(ring.holes[0]) == pytest.approx(ROD + abacus.BEAD_HOLE, abs=0.05)


def test_the_beads_sit_on_their_rods_with_room_to_slide():
    made = ab()
    rings = of_kind(made, abacus.PANEL_LABELS["ring"])
    xs = rod_xs(made)
    for ring in rings:
        lo, hi = bounds(ring)
        centre = 0.5 * (float(lo[0]) + float(hi[0]))
        assert min(abs(centre - x) for x in xs) < 0.01, "a bead is off its rod"
        assert 0.5 * (float(lo[1]) + float(hi[1])) == pytest.approx(0.0, abs=1e-9), \
            "the bead is centred on the rods"
        assert float(hi[2] - lo[2]) == pytest.approx(T, abs=1e-6), \
            "a ring is one sheet thick"
        assert float(hi[0] - lo[0]) <= BEAD + 0.05, "a ring is wider than its bead"
    beam = of_kind(made, abacus.PANEL_LABELS["beam"])[0]
    top = of_kind(made, abacus.PANEL_LABELS["top"])[0]
    blo, bhi = bounds(beam)
    tlo, _thi = bounds(top)
    low = [r for r in rings if bounds(r)[1][2] <= float(blo[2]) + 1e-6]
    up = [r for r in rings if bounds(r)[0][2] >= float(bhi[2]) - 1e-6]
    assert len(low) == RODS * 4 * LAYERS and len(up) == RODS * LAYERS
    # the lower beads rest on the bottom rail, the upper ones hang from the top rail: the
    # abacus shows zero, and both decks keep a free bead space above their beads
    assert min(float(bounds(r)[0][2]) for r in low) == pytest.approx(T)
    assert max(float(bounds(r)[1][2]) for r in low) <= float(blo[2]) - LAYERS * T + 1e-6
    assert max(float(bounds(r)[1][2]) for r in up) == pytest.approx(float(tlo[2]))
    assert min(float(bounds(r)[0][2]) for r in up) >= float(bhi[2]) + LAYERS * T - 1e-6
    # a school abacus: one deck, the beads at the bottom and four free spaces above
    school = abacus.abacus("school")
    srings = of_kind(school, abacus.PANEL_LABELS["ring"])
    stop = of_kind(school, abacus.PANEL_LABELS["top"])[0]
    assert min(float(bounds(r)[0][2]) for r in srings) == pytest.approx(T)
    assert max(float(bounds(r)[1][2]) for r in srings) <= \
        float(bounds(stop)[0][2]) - abacus.SCHOOL_FREE * LAYERS * T + 1e-6


def test_the_rings_of_a_bead_form_a_bicone():
    assert abacus._ring_scales(LAYERS) == (0.75, 1.0, 0.75)
    for layers in (2, 3, 4, 5):
        scales = abacus._ring_scales(layers)
        assert len(scales) == layers
        assert tuple(reversed(scales)) == scales, "the profile is symmetric"
        assert all(0.7 - 1e-9 <= v <= 1.0 for v in scales)
        assert scales[layers // 2] == max(scales), "the middle ring is the widest"
        assert all(scales[k] <= scales[k + 1] for k in range(layers // 2)), \
            "the rings widen towards the middle of the bead"
    made = ab()
    rings = of_kind(made, abacus.PANEL_LABELS["ring"])[:LAYERS]
    widths = [float(bounds(r)[1][0] - bounds(r)[0][0]) for r in rings]
    assert widths == pytest.approx([0.75 * BEAD, BEAD, 0.75 * BEAD], abs=0.05)


# ------------------------------------------------------------------ in 3D

def test_the_parts_do_not_touch_each_other():
    for kw in ({}, {"kind": "suanpan"}, {"kind": "school"}, {"t": 6.0, "layers": 5},
               {"bead": 30.0, "rods": 5}, {"t": 2.0, "layers": 2, "bead": 12.0,
                                           "rod": 3.0}, {"rail_h": 10.0, "fit": 0.5}):
        made = ab(**kw)
        mans = boxgen.panels_to_manifolds(made["panels"])
        assert len(mans) == len(made["panels"])
        whole = mf.Manifold.batch_boolean(mans, mf.OpType.Add)
        assert whole.volume() == pytest.approx(sum(m.volume() for m in mans), abs=1.0), kw
        boxes = [np.asarray(m.bounding_box(), dtype=float).reshape(2, 3) for m in mans]
        for i in range(len(mans)):
            for j in range(i + 1, len(mans)):
                if np.any(boxes[i][1] < boxes[j][0]) or np.any(boxes[j][1] < boxes[i][0]):
                    continue
                assert (mans[i] ^ mans[j]).volume() < 1.0, (kw, i, j)


def test_the_rail_tabs_pass_through_the_post_slots():
    for kw in ({}, {"kind": "school"}, {"kind": "suanpan", "fit": 0.4}):
        made = ab(**kw)
        posts = of_kind(made, abacus.PANEL_LABELS["post"])
        rails = [p for p in made["panels"]
                 if str(p.name) in (abacus.PANEL_LABELS["bottom"], abacus.PANEL_LABELS["top"],
                                    abacus.PANEL_LABELS["beam"])]
        for post in posts:
            lo, hi = bounds(post)
            assert float(hi[0] - lo[0]) == pytest.approx(float(kw.get("t", T)))
            assert float(hi[2] - lo[2]) > float(bounds(rails[0])[1][2]), \
                "the post reaches past the frame, so every slot lies in it"
            assert len(post.holes) == len(rails), "a slot for every rail"
            for slot in post.holes:
                w = world(post, slot)
                z0, z1 = float(w[:, 2].min()), float(w[:, 2].max())
                y0, y1 = float(w[:, 1].min()), float(w[:, 1].max())
                inside = [r for r in rails if z0 <= float(bounds(r)[0][2]) + 1e-6
                          and float(bounds(r)[1][2]) <= z1 + 1e-6]
                assert len(inside) == 1, "a rail lies in every slot"
                rail = inside[0]
                rlo, rhi = bounds(rail)
                assert y1 - y0 == pytest.approx(RAIL_H + float(kw.get("fit", FIT)))
                assert float(rhi[1] - rlo[1]) == pytest.approx(RAIL_H)
                # the tab of the rail runs through the whole post, flush with its outside
                assert float(rlo[0]) <= float(lo[0]) + 1e-6
                assert float(rhi[0]) >= float(hi[0]) - 1e-6


def test_the_post_is_wider_at_the_bottom_so_the_abacus_stands():
    made = ab()
    post = of_kind(made, abacus.PANEL_LABELS["post"])[0]
    q = np.asarray(post.points, dtype=float)
    bottom = q[q[:, 1] == q[:, 1].min(), 0]
    top = q[q[:, 1] == q[:, 1].max(), 0]
    assert float(np.ptp(bottom)) > float(np.ptp(top)), "the foot is wider than the top"
    assert float(np.ptp(bottom)) == pytest.approx(2.0 * abacus.POST_FOOT
                                                  + RAIL_H + 2.0 * abacus.POST_EDGE)
    lo, hi = bounds(post)
    assert float(lo[2]) < 0.0, "the post stands below the frame, on its foot"


# ------------------------------------------------------------------ on the sheet

def test_the_outlines_are_simple_and_the_parts_do_not_overlap():
    for kw in ({}, {"kind": "school", "bead": 30.0, "rods": 3}):
        made = ab(**kw)
        for part in made["parts"]:
            assert part["name"]
            assert_whole_outline(part["loop"])
            for hole in part["holes"]:
                assert_whole_outline(hole)
        boxes = [(np.asarray(p["loop"], dtype=float).min(axis=0),
                  np.asarray(p["loop"], dtype=float).max(axis=0)) for p in made["parts"]]
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                (a0, a1), (b0, b1) = boxes[i], boxes[j]
                apart = (a1[0] <= b0[0] or b1[0] <= a0[0] or a1[1] <= b0[1]
                         or b1[1] <= a0[1])
                assert apart, f"{kw}: parts {i} and {j} overlap"
        # the frame comes first, then the rings in a grid no wider than a sheet
        names = [str(p["name"]) for p in made["parts"]]
        assert names[-1] == str(abacus.PANEL_LABELS["ring"])
        assert names.count(str(abacus.PANEL_LABELS["ring"])) == made["rings"]
        assert all(n != str(abacus.PANEL_LABELS["ring"]) for n in names[:-made["rings"]]), \
            "the frame is laid out first"
        arr = np.vstack([np.asarray(q, dtype=float) for q in made["cut"]])
        assert float(arr[:, 0].min()) == pytest.approx(0.0)
        assert float(arr[:, 1].min()) == pytest.approx(0.0)
        rings = [p for p in made["parts"]
                 if str(p["name"]) == str(abacus.PANEL_LABELS["ring"])]
        assert len(rings) == made["rings"]
        r = np.vstack([np.asarray(p["loop"], dtype=float) for p in rings])
        frame = np.vstack([np.asarray(p["loop"], dtype=float)
                           for p in made["parts"][:-made["rings"]]])
        assert float(r[:, 0].max() - r[:, 0].min()) <= abacus.CUT_MAX, \
            "the grid of rings is no wider than a sheet"
        assert float(r[:, 1].max()) < float(frame[:, 1].min()), \
            "the rings hang below the frame, not among it"


def test_the_unit_dots_are_engraved_on_every_third_rod():
    dia = min(abacus.DOT_D, 0.6 * (0.5 * RAIL_H - 0.5 * (ROD + FIT)))
    for kind, marked in (("soroban", "beam"), ("school", "top")):
        made = ab(kind=kind)
        dots = [np.asarray(q, dtype=float) for q in made["engrave"]]
        rails = [p for p in made["parts"]
                 if str(p["name"]) == str(abacus.PANEL_LABELS[marked])]
        assert len(rails) == 1, "one strip of the frame carries the dots"
        rail = rails[0]
        q = np.asarray(rail["loop"], dtype=float)
        lo, hi = q.min(axis=0), q.max(axis=0)
        holes = sorted((0.5 * (np.asarray(h, dtype=float).min(axis=0)
                               + np.asarray(h, dtype=float).max(axis=0))
                        for h in rail["holes"]), key=lambda c: float(c[0]))
        assert len(dots) == len(range(2, len(holes), 3)), "every third rod carries a dot"
        for dot in dots:
            centre = 0.5 * (dot.min(axis=0) + dot.max(axis=0))
            assert float(np.ptp(dot[:, 0])) == pytest.approx(
                float(np.ptp(dot[:, 1])), abs=0.05), "the dot is round"
            assert float(np.ptp(dot[:, 0])) <= dia + 1e-6, \
                "the dot is the size the rail allows"
            assert lo[0] < centre[0] < hi[0] and lo[1] < centre[1] < hi[1], \
                "the dot lies on the strip it is engraved on"
            assert min(abs(centre[0] - h[0]) for h in holes) < 0.05, "a dot is off its rod"
            assert holes[0][1] - centre[1] > 0.5 * (dia + ROD + FIT), \
                "the dot lies between the edge of the rail and its row of holes"
            for h in holes:
                assert float(np.linalg.norm(h - centre)) > 0.5 * (dia + ROD + FIT), \
                    "a dot runs into a hole of a rod"
    assert not of_kind(ab(kind="school"), abacus.PANEL_LABELS["beam"]), \
        "a school abacus has no beam, so its dots are on the top rail"


# ------------------------------------------------------------------ what it refuses

def test_the_abacus_refuses_what_it_cannot_cut():
    with pytest.raises(ValueError, match="soroban, a suanpan or a school"):
        abacus.abacus("slide rule")
    with pytest.raises(ValueError, match="between 3 and 21"):
        ab(rods=2)
    with pytest.raises(ValueError, match="too thick"):
        ab(rod=6.0, bead=10.0)
    with pytest.raises(ValueError, match="between 2 and 5"):
        ab(layers=6)
    with pytest.raises(ValueError, match="between 2 and 16"):
        abacus.abacus("school", base=1)
    with pytest.raises(ValueError, match="between 2 and 16"):
        abacus.abacus("school", beads=20)
    with pytest.raises(ValueError, match="between 2 and 6"):
        ab(t=7.0)
    with pytest.raises(ValueError, match="between 0 and 0.5"):
        ab(fit=0.6)
    with pytest.raises(ValueError, match="between 3 and 6"):
        ab(rod=2.0)
    with pytest.raises(ValueError, match="between 10 and 30"):
        ab(bead=9.0)
    with pytest.raises(ValueError, match="between 10 and 40"):
        ab(rail_h=5.0)
    # the borders of every range are fine, and the widest abacus comes out
    assert ab(rods=3, bead=11.0, rod=3.0, layers=2, rail_h=10.0, fit=0.5, t=2.0)
    assert ab(rod=4.0, bead=14.0), "a rod with room to spare in its bead passes"
    with pytest.raises(ValueError, match="too thick"):
        ab(rod=4.0, bead=13.0)
    assert ab(rods=21, bead=30.0, t=6.0, layers=5)
    big = ab(rods=21, bead=30.0, t=6.0, layers=5)
    assert big["beads"] == 21 * 5 and big["rings"] == 21 * 25
    assert big["size"][0] > 600.0


# ------------------------------------------------------------------ in the window

def test_the_abacus_follows_the_bookends_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Abacus") == labels.index("Bookends") + 1
    assert labels.index("Key Rack") == labels.index("Abacus") + 1


def accept_with(**kw):
    """Patch `exec` so the dialog is filled with `kw` and accepted: a number to the spin
    boxes and a string to the kind combo."""
    def fill(dlg):
        for name, value in kw.items():
            dial = getattr(dlg, name)
            if isinstance(value, str):
                dial.setCurrentIndex(max(0, dial.findData(value)))
            else:
                dial.setValue(value)
        return QDialog.Accepted
    return fill


def test_the_command_puts_the_frame_and_the_rings_on_the_worksheet(win, monkeypatch):
    monkeypatch.setattr(app_module.QDialog, "exec", accept_with())
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    b = win.doc.sheet.bounds()
    dx = float(b[2]) + max(0.0, float(win.doc.sheet.sheet_gap or 0.0)) if b is not None \
        else 0.0
    dy = float(b[1]) if b is not None else 0.0
    added = win.abacus_dialog()
    sheet = win.doc.sheet
    cut = sheet.default_layer("cut")
    made = ab()
    assert added and len(win.doc.undo_stack) == steps + 1
    assert len(sheet.paths) == len(before) + len(added)
    assert all(p.layer in (cut, sheet.default_layer("engrave")) for p in added)
    assert sum(1 for p in added if p.layer == cut) == len(made["cut"]), \
        "every loop of every part is on the cut layer"
    dots = [p for p in added if p.layer != cut]
    assert len(dots) == len(made["engrave"]) and dots, "the unit dots are on the engrave " \
                                                       "layer"
    assert all(p.closed and p.filled for p in added)
    assert all(p in win.sheet_view.selected_paths() for p in added)
    pts = np.vstack([np.asarray(p.pts, dtype=float) for p in added])
    assert float(pts[:, 0].min()) == pytest.approx(dx), "the abacus takes the free place"
    assert float(pts[:, 1].min()) == pytest.approx(dy)
    assert "13 rods, 65 beads (195 rings)" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before, "the abacus is not one undo step"


def test_the_command_says_what_is_wrong_instead_of_placing_anything(win, monkeypatch):
    monkeypatch.setattr(app_module.QDialog, "exec", accept_with(rod=6.0, bead=10.0))
    before = list(win.doc.sheet.paths)
    assert win.abacus_dialog() is None
    assert "too thick" in win.hint.text()
    assert win.doc.sheet.paths == before


def test_the_dialog_counts_the_rods_and_says_what_comes_out(win):
    dlg = AbacusDialog(win)
    assert dlg.info.text().startswith("13 rods, 65 beads (195 rings), ")
    assert dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
    dlg.rods.setValue(5)
    assert dlg.info.text().startswith("5 rods, 25 beads (75 rings), ")
    dlg.kind.setCurrentIndex(2)                  # a school abacus
    assert dlg.base.isEnabled() and dlg.beads.isEnabled()
    dlg.base.setValue(2)
    assert dlg.beads.value() == 2, "the beads per rod follow the base"
    dlg.beads.setValue(4)
    dlg.base.setValue(3)
    assert dlg.beads.value() == 4, "the beads keep what the user set"
    dlg.bead.setValue(10.0)
    dlg.rod.setValue(6.0)
    assert "too thick" in dlg.info.text()
    assert not dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
    dlg.close()


def test_the_dialog_starts_at_the_last_values_and_remembers_the_new_ones(win, monkeypatch):
    seen = {}

    def fill(dlg):
        seen["title"] = dlg.windowTitle()
        seen["start"] = (dlg.kind.currentData(), dlg.rods.value(), dlg.base.value(),
                         dlg.beads.value(), dlg.thickness.value(), dlg.rod.value(),
                         dlg.bead.value(), dlg.layers.value())
        dlg.kind.setCurrentIndex(2)              # a school abacus
        dlg.rods.setValue(7)
        dlg.base.setValue(4)
        dlg.thickness.setValue(4.5)
        dlg.rod.setValue(5.0)
        dlg.bead.setValue(24.0)
        dlg.layers.setValue(4)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.settings.abacus_kind = "suanpan"
    win.settings.abacus_rods = 9
    win.settings.abacus_base = 6
    win.settings.abacus_beads = 6
    win.settings.abacus_t = 2.5
    win.settings.abacus_rod = 3.0
    win.settings.abacus_bead = 14.0
    win.settings.abacus_layers = 2
    win.abacus_dialog()
    assert seen["title"] == "Abacus"
    assert seen["start"] == ("suanpan", 9, 6, 6, pytest.approx(2.5), pytest.approx(3.0),
                             pytest.approx(14.0), 2)
    assert win.settings.abacus_kind == "school"
    assert win.settings.abacus_rods == 7
    assert win.settings.abacus_base == 4
    assert win.settings.abacus_t == pytest.approx(4.5)
    assert win.settings.abacus_bead == pytest.approx(24.0)
    assert win.settings.abacus_layers == 4
    s = app_module.Settings()
    assert s.abacus_rod == pytest.approx(5.0), "the settings are saved"
    dlg = AbacusDialog(win)
    assert dlg.rods.value() == 7, "the numbers come back on the next dialog"
    assert dlg.bead.value() == pytest.approx(24.0)
    assert dlg.layers.value() == 4
    dlg.close()


def test_the_preview_draws_the_abacus_and_its_parts(win):
    dlg = AbacusDialog(win)
    dlg.preview.setFixedSize(480, 300)
    dlg.show()
    QCoreApplication.processEvents()
    img = dlg.preview.grab().toImage()
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    ink = int(np.count_nonzero(a[:, :, :3].min(axis=2) < 200))
    assert ink > 500, "the preview drew nothing"
    dlg.rods.setValue(5)
    QCoreApplication.processEvents()
    img = dlg.preview.grab().toImage()
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    more = int(np.count_nonzero(a[:, :, :3].min(axis=2) < 200))
    assert more > 200, "the preview drew nothing after a change"
    assert more != ink, "the preview did not change with the abacus"
    dlg.close()


def test_the_part_names_follow_the_language_picked_after_import():
    from volura import i18n
    old = i18n.language()
    try:
        i18n.set_language("en")
        names = [str(p.name) for p in ab()["panels"]]
        assert names[:5] == ["End post", "Bottom rail", "End post", "Beam", "Top rail"], \
            "a post between two rails on the worksheet, and so in the model"
        assert set(names[5:]) == {"Bead ring"}
        i18n.set_language("nl")
        names = [str(p.name) for p in ab()["panels"]]
        assert names[:5] == ["Zijstijl", "Onderlat", "Zijstijl", "Rekenbalk", "Bovenlat"]
        assert set(names[5:]) == {"Kraalring"}
    finally:
        i18n.set_language(old or "en")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))

@pytest.mark.parametrize("layers", (2, 3, 5))
def test_the_rings_on_the_worksheet_are_the_rings_of_the_beads(layers):
    # the layout cuts every ring at the size the 3D preview shows: the narrow outer
    # rings of a bead too, not a stack of full rings that is no bicone
    made = ab(layers=layers)
    name = abacus.PANEL_LABELS["ring"]
    flat = sorted(round(float(np.ptp(np.asarray(p["loop"], dtype=float)[:, 0])), 2)
                  for p in made["parts"] if p["name"] == name)
    built = sorted(round(float(bounds(r)[1][0] - bounds(r)[0][0]), 2)
                   for r in of_kind(made, name))
    assert len(flat) == len(built) == made["rings"]
    assert np.allclose(flat, built, atol=0.05)
    assert min(flat) < BEAD - 1.0


@pytest.mark.parametrize("t", (2.0, 3.0, 6.0))
def test_the_rods_never_reach_below_the_feet(t):
    # the posts stand t below the bottom rail; a rod centred on the frame with the
    # length the result gives, sticking out ROD_OUT at the top, stays above the table
    made = ab(t=t)
    rod = made["dowels"][0]["length"]
    frame_h = made["size"][2] - 2.0 * t        # bottom rail to top of the top rail
    below = rod - frame_h - abacus.ROD_OUT
    assert 0.0 < below <= t - abacus.FOOT_CLEAR + 1e-9
