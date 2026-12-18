"""Reading a KiCad board (volura/kicad_board.py): the outline, the holes, the connectors.

The boards here are written out by hand as text, in the syntax KiCad 8 writes and once in
the syntax of KiCad 5, so the tests say what the reader sees: a rectangle of four lines is
50 × 30 mm with an area of 1500 and one loop; a rectangle with rounded corners is
`50 × 30 − (4 − π) × 3²`, in both the KiCad 6 `(start)(mid)(end)` arc and the KiCad 5
`(start)(end)(angle)` arc; a slot inside the board is a second loop, behind the outer edge.

The frame of a `Board` is the outline turned so that its bounding box starts at (0, 0) with
y up, which is the other way round from the file: a hole KiCad puts at (15, 25) near the
top-left of a 50 × 30 board that starts at (10, 20) lands at (5, 25).

Run with:  python -m pytest tests/test_kicad_board.py
"""
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest  # noqa: E402

from volura import kicad_board as kb  # noqa: E402

R = 3.0                                    #: the radius of the rounded corners
ROUNDED = 50.0 * 30.0 - (4.0 - math.pi) * R * R


def pcb(*forms, **kw):
    """A KiCad 8 board of `forms`, with a general block unless the test takes it out."""
    head = "(kicad_pcb (version 20240331) (generator pcbnew)\n"
    if kw.get("general", True):
        head += "  (general (thickness %s))\n" % kw.get("thickness", 1.6)
    return head + "\n".join(forms) + "\n)\n"


def line(x0, y0, x1, y1, layer=kb.EDGE_CUTS):
    """A gr_line on a layer of a board."""
    return ('  (gr_line (start %g %g) (end %g %g) (stroke (width 0.1) (type default))'
            ' (layer "%s"))' % (x0, y0, x1, y1, layer))


def rect(x0, y0, x1, y1):
    """The four lines of a rectangle from (x0, y0) to (x1, y1)."""
    return [line(x0, y0, x1, y0), line(x1, y0, x1, y1), line(x1, y1, x0, y1),
            line(x0, y1, x0, y0)]


def arc(x0, y0, xm, ym, x1, y1):
    """A gr_arc of KiCad 6, through its three points."""
    return ('  (gr_arc (start %g %g) (mid %g %g) (end %g %g) (layer "%s") (width 0.1))'
            % (x0, y0, xm, ym, x1, y1, kb.EDGE_CUTS))


def rounded():
    """A 50 × 30 rectangle with corners of R, as KiCad 6 writes it."""
    corner = R * (1.0 - math.sqrt(0.5))      # the middle point of a 90° arc, at 45°
    return [line(R, 0, 50 - R, 0),
            arc(50 - R, 0, 50 - corner, corner, 50, R),
            line(50, R, 50, 30 - R),
            arc(50, 30 - R, 50 - corner, 30 - corner, 50 - R, 30),
            line(50 - R, 30, R, 30),
            arc(R, 30, corner, 30 - corner, 0, 30 - R),
            line(0, 30 - R, 0, R),
            arc(0, R, corner, corner, R, 0)]


def old_arc(x0, y0, x1, y1, angle):
    """A gr_arc of KiCad 5, of its start and end point and the angle between them."""
    return ('  (gr_arc (start %g %g) (angle %g) (end %g %g) (layer "%s") (width 0.15))'
            % (x0, y0, angle, x1, y1, kb.EDGE_CUTS))


def old_rounded():
    """The same rounded rectangle as KiCad 5 writes it. It walks the board the way KiCad 5
    counts its angles: counter-clockwise on the screen, so every corner is +90."""
    return [line(0, R, 0, 30 - R), old_arc(0, 30 - R, R, 30, 90),
            line(R, 30, 50 - R, 30), old_arc(50 - R, 30, 50, 30 - R, 90),
            line(50, 30 - R, 50, R), old_arc(50, R, 50 - R, 0, 90),
            line(50 - R, 0, R, 0), old_arc(R, 0, 0, R, 90)]


def hole(x, y, **kw):
    """A footprint of a mounting hole with one pad in it, as KiCad 8 writes it.

    `net` is the name of the net the pad is on: nothing at all leaves the pad without a net
    form, "" gives it the empty name KiCad writes for a pad on no net.
    """
    size = kw.get("size", 3.2)
    net = "" if kw.get("net") is None else ' (net 1 "%s")' % kw["net"]
    return ('  (footprint "%s"\n    (layer "%s") (at %g %g %g)\n'
            '    (property "Reference" "%s")\n'
            '    (pad "" %s circle (at %s) (size %g %g) (drill %g) (layers "*.Cu" "*.Mask")%s)\n'
            '  )' % (kw.get("name", "MountingHole:MountingHole_3.2mm_M3"),
                     kw.get("layer", "F.Cu"), x, y, kw.get("angle", 0.0), kw.get("ref", "H1"),
                     kw.get("kind", "np_thru_hole"), kw.get("at", "0 0"), size, size,
                     kw.get("drill", size), net))


def court(x0, y0, x1, y1):
    """The four lines of a courtyard box, in the coordinates of the footprint."""
    return [(x0, y0, x0, y1), (x1, y0, x1, y1), (x0, y0, x1, y0), (x0, y1, x1, y1)]


def connector(ref, name, x, y, box, **kw):
    """A footprint of `name` at (x, y), with a courtyard around `box`."""
    lines = "".join('    (fp_line (start %g %g) (end %g %g) (layer "%s") (width 0.05))\n'
                    % (x0, y0, x1, y1, kw.get("layer", "F.CrtYd")) for x0, y0, x1, y1 in box)
    return ('  (footprint "%s" (layer "%s") (at %g %g %g)\n'
            '    (property "Reference" "%s")\n%s  )\n'
            % (name, kw.get("fp", "F.Cu"), x, y, kw.get("angle", 0.0), ref, lines))


def area(loop):
    """The area of a closed loop of points, by the shoelace."""
    total = 0.0
    for i, (x, y) in enumerate(loop):
        nx, ny = loop[(i + 1) % len(loop)]
        total += x * ny - nx * y
    return 0.5 * abs(total)


# ------------------------------------------------------------------ the S-expressions

def test_sexpr_keeps_the_forms_and_their_atoms():
    assert kb.parse_sexpr('  (a "b c" (d 1.5))\n(e)\n') == [["a", "b c", ["d", "1.5"]], ["e"]]


def test_sexpr_works_out_the_escapes_of_a_string():
    assert kb.parse_sexpr(r'(note "say \"hi\" \\ and \n on")') \
        == [["note", 'say "hi" \\ and \n on']]


def test_sexpr_ignores_a_stray_parenthesis_and_a_file_that_stops_halfway():
    assert kb.parse_sexpr(") (a)") == [["a"]]
    assert kb.parse_sexpr("(a (b") == [["a", ["b"]]]
    assert kb.parse_sexpr("") == []


# ------------------------------------------------------------------ the outline

def test_a_rectangle_of_four_lines():
    board = kb.read_board(pcb(*rect(0, 0, 50, 30)))
    assert board.size == (50.0, 30.0)
    assert board.origin == (0.0, 0.0)
    assert len(board.outline) == 1
    assert area(board.outline[0]) == pytest.approx(1500.0)
    assert board.thickness == pytest.approx(1.6)


def test_y_points_up_and_the_board_starts_at_zero():
    # the board lies at (10, 20) in the file and its hole is 5 mm below its top edge
    board = kb.read_board(pcb(*rect(10, 20, 60, 50), hole(15, 25)))
    assert board.origin == (10.0, 20.0)
    assert board.size == (50.0, 30.0)
    assert board.holes == [(5.0, 25.0, pytest.approx(3.2))]


def test_a_gr_rect_is_one_loop():
    board = kb.read_board(pcb('  (gr_rect (start 0 0) (end 50 30)'
                              ' (layer "Edge.Cuts") (width 0.1))'))
    assert board.size == (50.0, 30.0)
    assert len(board.outline) == 1
    assert area(board.outline[0]) == pytest.approx(1500.0)


def test_rounded_corners_with_arcs_of_three_points():
    board = kb.read_board(pcb(*rounded()))
    assert len(board.outline) == 1
    assert area(board.outline[0]) == pytest.approx(ROUNDED, abs=0.5)


def test_rounded_corners_with_the_arcs_of_kicad_5():
    board = kb.read_board(pcb(*old_rounded()))
    assert len(board.outline) == 1
    assert area(board.outline[0]) == pytest.approx(ROUNDED, abs=0.5)
    assert board.size == (50.0, 30.0)


def test_a_cut_out_is_a_loop_behind_the_outer_edge():
    board = kb.read_board(pcb(*rect(0, 0, 50, 30), *rect(20, 10, 30, 20)))
    assert len(board.outline) == 2
    assert area(board.outline[0]) == pytest.approx(1500.0)     # the outer edge comes first
    assert area(board.outline[1]) == pytest.approx(100.0)


def test_the_outline_of_a_footprint_is_moved_and_turned():
    # the board of a footprint: a rectangle of four lines around its own origin, turned 90°
    forms = ['  (footprint "Mech:Board" (layer "F.Cu") (at 10 20 90)',
             '    (gr_line (start -25 -15) (end 25 -15) (layer "Edge.Cuts") (width 0.1))',
             '    (gr_line (start 25 -15) (end 25 15) (layer "Edge.Cuts") (width 0.1))',
             '    (gr_line (start 25 15) (end -25 15) (layer "Edge.Cuts") (width 0.1))',
             '    (gr_line (start -25 15) (end -25 -15) (layer "Edge.Cuts") (width 0.1))',
             "  )"]
    board = kb.read_board(pcb(*forms))
    assert board.size == (30.0, 50.0)                          # turned a quarter
    assert area(board.outline[0]) == pytest.approx(1500.0)


def test_an_outline_with_a_gap_is_refused():
    forms = rect(0, 0, 50, 30)
    forms[3] = line(0, 30, 0, 5)                               # short of the first point
    with pytest.raises(ValueError) as caught:
        kb.read_board(pcb(*forms))
    assert "not closed" in str(caught.value)
    assert "(0, 5)" in str(caught.value)                       # the point where it stopped


# ------------------------------------------------------------------ the mounting holes

def test_a_mounting_hole_that_is_turned_with_its_footprint():
    # the hole is 2 mm to the right of the footprint, which is turned 90°: it ends up above it
    board = kb.read_board(pcb(*rect(0, 0, 50, 30), hole(10, 20, angle=90.0, at="2 0")))
    assert board.holes == [(10.0, 12.0, pytest.approx(3.2))]


def test_a_non_plated_hole_in_any_footprint():
    board = kb.read_board(pcb(*rect(0, 0, 50, 30),
                              hole(5, 5, name="Connector_Boost:TP", ref="TP1")))
    assert board.holes == [(5.0, 25.0, pytest.approx(3.2))]


def test_a_big_through_hole_with_no_net_is_a_hole():
    forms = rect(0, 0, 50, 30)
    for x, size, net in ((5, 2.5, None), (10, 3.0, ""), (15, 2.5, "VCC"), (25, 1.0, "")):
        forms.append(hole(x, 5, name="Connector_Boost:TP", kind="thru_hole", size=size,
                          drill=size, net=net))
    board = kb.read_board(pcb(*forms))
    # a pad on a net is no hole and a pad of 1 mm is too small for a screw
    assert board.holes == [(5.0, 25.0, pytest.approx(2.5)), (10.0, 25.0, pytest.approx(3.0))]


def test_two_holes_close_together_are_one():
    board = kb.read_board(pcb(*rect(0, 0, 50, 30),
                              hole(5, 5, drill=3.2), hole(5.05, 5, drill=2.5)))
    assert board.holes == [(5.0, 25.0, pytest.approx(3.2))]


def test_a_hole_of_a_footprint_that_says_nothing_else():
    # no reference, no at of its own and a pad without a drill: its size is the hole
    forms = ['  (footprint "MountingHole:MountingHole_3.2" (layer "F.Cu")',
             '    (pad "" np_thru_hole circle (at 5 5) (size 3.2 3.2))',
             "  )"]
    board = kb.read_board(pcb(*rect(0, 0, 50, 30), *forms))
    assert board.holes == [(5.0, 25.0, pytest.approx(3.2))]


def test_a_kicad_5_file_that_writes_its_words_bare():
    text = ("(kicad_pcb (version 20171130)\n"
            "  (general (thickness 1.6))\n"
            "  (gr_line (start 0 0) (end 50 0) (layer Edge.Cuts) (width 0.15))\n"
            "  (gr_line (start 50 0) (end 50 30) (layer Edge.Cuts) (width 0.15))\n"
            "  (gr_line (start 50 30) (end 0 30) (layer Edge.Cuts) (width 0.15))\n"
            "  (gr_line (start 0 30) (end 0 0) (layer Edge.Cuts) (width 0.15))\n"
            '  (module Mounting_Holes:Mount (layer F.Cu) (at 20 10 0)\n'
            '    (fp_text reference H2 (at 0 0) (layer F.SilkS))\n'
            '    (pad 1 thru_hole circle (at 0 0) (size 4 4) (drill 3.2) (layers *.Cu))\n'
            "  )\n)\n")
    board = kb.read_board(text)
    assert board.size == (50.0, 30.0)
    assert board.holes == [(20.0, 20.0, pytest.approx(3.2))]


# ------------------------------------------------------------------ the connectors

def test_a_usb_c_at_the_left_edge():
    forms = rect(0, 0, 50, 30)
    forms.append(connector("J1", "Connector_USB:USB_C_Receptacle", 0, 8, court(-1, -5, 3, 5)))
    board = kb.read_board(pcb(*forms))
    assert len(board.connectors) == 1
    found = board.connectors[0]
    assert (found.ref, found.side, found.kind) == ("J1", "left", "USB_C")
    assert found.z_top == pytest.approx(3.5)
    # the courtyard runs from y 3 to y 13 in the file, so from 17 to 27 in the frame
    assert (found.start, found.end) == pytest.approx((17.0, 27.0))


def test_a_connector_in_the_middle_of_the_board_is_not_one():
    forms = rect(0, 0, 50, 30)
    forms.append(connector("J2", "PinHeader:PinHeader_1x04_P2.54mm_Vertical", 25, 15,
                           court(-5, -5, 5, 5)))
    assert kb.read_board(pcb(*forms)).connectors == []


def test_a_part_in_the_middle_that_is_no_connector_by_its_reference():
    forms = rect(0, 0, 50, 30)
    forms.append(connector("R1", "Resistor_SMD:R_0805_2012Metric", 0, 15, court(-1, -1, 1, 1)))
    assert kb.read_board(pcb(*forms)).connectors == []


def test_a_connector_without_a_courtyard_is_taken_by_its_pads():
    forms = rect(0, 0, 50, 30)
    forms.append('  (footprint "Connector_PinHeader_2.54mm:PinHeader_1x04_P2.54mm_Vertical"\n'
                 '    (layer "F.Cu") (at 0 15 0)\n'
                 '    (property "Reference" "J6")\n'
                 '    (pad "1" thru_hole roundrect (at 0 -3.81) (size 1.7 1.7)'
                 ' (drill 1.0) (layers "*.Cu"))\n'
                 '    (pad "2" thru_hole roundrect (at 0 3.81) (size 1.7 1.7)'
                 ' (drill 1.0) (layers "*.Cu"))\n  )')
    board = kb.read_board(pcb(*forms))
    assert [(c.ref, c.side, c.kind, c.z_top) for c in board.connectors] \
        == [("J6", "left", "PinHeader", 9.0)]
    assert board.holes == []                      # its 1 mm pads are no mounting holes


def test_a_connector_on_the_back_is_below_the_board():
    forms = rect(0, 0, 50, 30)
    forms.append(connector("J4", "Connector_BarrelJack:BarrelJack", 0, 15, court(-1, -5, 3, 5),
                           fp="B.Cu", layer="B.CrtYd"))
    board = kb.read_board(pcb(*forms))
    assert len(board.connectors) == 1
    assert board.connectors[0].z_top == pytest.approx(-11.0)


def test_a_horizontal_pin_header_stands_lower():
    forms = rect(0, 0, 50, 30)
    forms.append(connector("J5", "PinHeader:PinHeader_1x04_P2.54mm_Horizontal", 0, 15,
                           court(-1, -5, 3, 5)))
    board = kb.read_board(pcb(*forms))
    assert (board.connectors[0].kind, board.connectors[0].z_top) == ("PinHeader", 3.0)


# ------------------------------------------------------------------ what is refused

@pytest.mark.parametrize("text", ["", "   \n", "hello world", "(version 20240331)",
                                  "(net 1 \"VCC\")\n"])
def test_a_file_that_is_no_board(text):
    with pytest.raises(ValueError, match="not a KiCad board file"):
        kb.read_board(text)


def test_a_board_without_an_outline():
    with pytest.raises(ValueError, match="no outline"):
        kb.read_board(pcb('  (footprint "Resistor_SMD:R_0805" (layer "F.Cu") (at 1 1 0))'))


def test_a_path_and_bytes_give_the_same_board(tmp_path):
    text = pcb(*rect(0, 0, 50, 30))
    path = tmp_path / "board.kicad_pcb"
    path.write_text(text, encoding="utf-8")
    assert kb.read_board(str(path)).size == (50.0, 30.0)
    assert kb.read_board(text.encode("utf-8")).size == (50.0, 30.0)


def test_a_board_that_says_no_thickness_gets_the_default():
    assert kb.read_board(pcb(*rect(0, 0, 50, 30), general=False)).thickness == 1.6
    assert kb.read_board(pcb(*rect(0, 0, 50, 30), thickness=2.0)).thickness == 2.0


# ------------------------------------------------------------------ a big board

def test_a_big_board_parses_in_time():
    """A board of 5 MB, a board with a few thousand parts, reads in a moment.

    On a machine that is left alone that takes about 1.5 s, less than the two seconds a board
    may take. The limit here is more generous: the whole test suite runs over every core of
    the computer at once, and a test that watches the clock must not fail on a busy one.
    """
    foot = ('  (footprint "Resistor_SMD:R_0805_2012Metric"\n'
            '    (layer "F.Cu")\n'
            '    (at 10 10 90)\n'
            '    (descr "Resistor SMD 0805 (2012), hand soldering")\n'
            '    (property "Reference" "R1" (at 0 0 90) (layer "F.SilkS")\n'
            '      (effects (font (size 1 1) (thickness 0.15)))\n'
            '    )\n'
            '    (property "Value" "10k" (at 0 0 90) (layer "F.Fab")\n'
            '      (effects (font (size 1 1) (thickness 0.15)))\n'
            '    )\n'
            '    (attr smd)\n'
            '    (fp_line (start -0.25 -0.9) (end 0.25 -0.9) (stroke (width 0.12)'
            ' (type default)) (layer "F.SilkS"))\n'
            '    (pad "1" smd roundrect (at -0.95 0 90) (size 1 1.3)'
            ' (layers "F.Cu" "F.Paste" "F.Mask") (roundrect_ratio 10))\n'
            '    (pad "2" smd roundrect (at 0.95 0 90) (size 1 1.3)'
            ' (layers "F.Cu" "F.Paste" "F.Mask") (roundrect_ratio 10))\n'
            '  )')
    forms = rect(0, 0, 200, 150)
    how_many = 5 * 1024 * 1024 // (len(foot) + 1) + 2            # enough to fill 5 MB
    text = pcb(*forms, *([foot] * how_many))
    assert len(text) >= 5 * 1024 * 1024
    start = time.perf_counter()
    board = kb.read_board(text)
    took = time.perf_counter() - start
    assert took < 5.0, "reading a board of 5 MB took %.1f s" % took
    assert board.size == (200.0, 150.0)