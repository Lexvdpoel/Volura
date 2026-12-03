"""Print Check one spot at a time: ops.spots splits the problems into the separate holes,
chains and patches they are made of, and ops.repair_spot repairs one of them."""
import os
import sys

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_inspect import box, doc_of, face_at, volume, normals_point_out  # noqa: E402

from volura import ops                              # noqa: E402
from volura.brep import Entities                    # noqa: E402


def two_holes():
    """A box without its top and without its bottom: two holes that share no vertex."""
    ents = box()
    ents.erase_faces([face_at(ents, 20, 15, 10), face_at(ents, 20, 15, 0)])
    return ents


def test_every_hole_is_a_spot_of_its_own():
    doc = doc_of(two_holes())
    probs = ops.inspect(doc)
    assert [p.kind for p in probs] == [ops.OPEN_EDGE]
    assert len(probs[0].edges) == 8, "inspect keeps the two holes as one problem"
    spots = ops.spots(doc, probs)
    assert [s.kind for s in spots] == [ops.OPEN_EDGE, ops.OPEN_EDGE]
    assert [len(s.edges) for s in spots] == [4, 4]
    assert not set(spots[0].edges) & set(spots[1].edges)
    zs = [float(s.point[2]) for s in spots]
    assert zs == sorted(zs), "the spots run from the bottom up"
    assert "4" in spots[0].text()


def test_a_clean_model_has_no_spots():
    assert ops.spots(doc_of(box())) == []


def test_repairing_one_hole_leaves_the_other():
    doc = doc_of(two_holes(), group=True)
    first = ops.spots(doc)[0]
    undo = len(doc.undo_stack)
    assert ops.repair_spot(doc, first)
    assert len(doc.undo_stack) == undo + 1, "one undo step per repair"
    left = ops.spots(doc)
    assert len(left) == 1 and left[0].kind == ops.OPEN_EDGE
    assert float(left[0].point[2]) > 5.0, "the bottom was closed, the top is still open"
    assert ops.repair_spot(doc, left[0])
    assert ops.spots(doc) == []
    ents = doc.groups[0].ents
    assert volume(ents) == 12000.0
    normals_point_out(ents)
    doc.undo()
    assert len(ops.spots(doc)) == 1, "undo brings the last hole back"


def octahedron(skip=()):
    """An octahedron of triangles, without the faces whose index is in `skip`."""
    ents = Entities()
    V = [np.array(v, dtype=float) for v in ((10, 0, 0), (0, 10, 0), (-10, 0, 0), (0, -10, 0))]
    top, bottom = np.array([0.0, 0, 10]), np.array([0.0, 0, -10])
    tris = []
    for i in range(4):
        tris.append((V[i], V[(i + 1) % 4], top))
        tris.append((V[(i + 1) % 4], V[i], bottom))
    for k, (a, b, c) in enumerate(tris):
        if k in skip:
            continue
        ops._add_triangle(ents, a, b, c)
    return ents


def test_a_hole_that_is_not_flat_is_filled_with_triangles():
    # two neighbouring faces of an octahedron gone: the four open edges make a skew loop
    # that no single flat face closes
    assert ops.spots(doc_of(octahedron())) == []
    doc = doc_of(octahedron(skip=(0, 6)))
    spot = ops.spots(doc)
    assert [s.kind for s in spot] == [ops.OPEN_EDGE] and len(spot[0].edges) == 4
    assert ops.repair_spot(doc, spot[0])
    assert ops.spots(doc) == []
    assert volume(doc.root) > 0.0


def test_loose_edges_are_removed_and_nothing_to_do_makes_no_undo_step():
    ents = box()
    ents.add_segment(np.array([60.0, 0, 0]), np.array([80.0, 0, 0]))
    ents.add_segment(np.array([60.0, 40, 0]), np.array([80.0, 40, 0]))
    doc = doc_of(ents)
    spots = ops.spots(doc)
    assert [s.kind for s in spots] == [ops.LOOSE_EDGE, ops.LOOSE_EDGE]
    assert ops.repair_spot(doc, spots[0])
    assert len(ops.spots(doc)) == 1
    undo = len(doc.undo_stack)
    assert not ops.repair_spot(doc, spots[0]), "that spot is gone already"
    assert len(doc.undo_stack) == undo


def test_a_spot_that_is_already_gone_changes_nothing():
    doc = doc_of(box())
    undo = len(doc.undo_stack)
    assert not ops.repair_spot(doc, ops.Problem(ops.OPEN_EDGE, doc.active, "x", edges=[]))
    assert len(doc.undo_stack) == undo


def three_holes():
    """Three holes in two parts: a box without its top and its bottom, and one without its
    top."""
    a = two_holes()
    b = box()
    b.erase_faces([face_at(b, 20, 15, 10)])
    return a, b


def test_the_panel_walks_through_the_spots_and_repairs_one():
    from PySide6.QtWidgets import QApplication
    from volura.app import MainWindow
    QApplication.instance() or QApplication(sys.argv[:1])
    win = MainWindow()
    try:
        a, b = three_holes()
        win.doc.add_group(a, "#f23b3b")
        win.doc.add_group(b, "#3bf23b")
        panel = win.print_panel
        panel.refresh()
        assert len(panel.problems) == 3
        assert panel.b_next.isEnabled() and panel.b_spot.isEnabled()
        assert "3" in panel.where.text()
        panel.step(1)
        assert panel.current() == 0 and panel.where.text().startswith("Spot 1 of 3")
        assert win.view.problem_items == panel.problems[0].items()
        panel.step(1)
        panel.step(1)
        assert panel.current() == 2
        panel.step(1)
        assert panel.current() == 0, "Next goes round"
        panel.step(-1)
        assert panel.current() == 2, "and so does Previous"
        panel.repair_current()
        assert len(panel.problems) == 2
        assert panel.current() == 1, "after a repair the next remaining spot is shown"
        assert "repaired" in win.hint.text()
        win.doc.undo()
        panel.refresh()
        assert len(panel.problems) == 3
        win.show_print_spots()
        assert panel.current() == 0
    finally:
        win.doc.dirty = False
        win.close()


def test_without_problems_the_walk_buttons_are_off():
    from PySide6.QtWidgets import QApplication
    from volura.app import MainWindow
    QApplication.instance() or QApplication(sys.argv[:1])
    win = MainWindow()
    try:
        win.doc.add_group(box(), "#f23b3b")
        win.print_panel.refresh()
        assert not win.print_panel.b_next.isEnabled()
        assert not win.print_panel.b_spot.isEnabled()
        win.print_panel.step(1)
        win.print_panel.repair_current()
    finally:
        win.doc.dirty = False
        win.close()
