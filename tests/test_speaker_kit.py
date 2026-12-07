"""What a cabinet costs: the boards, the screws, the glue and the damping.

``speaker_kit`` turns a design into a shopping list, and every number of that list is
checked here against the rule it claims to follow, not against a number the module happened
to produce: the packing is checked by the geometry of what it placed (nothing overlaps,
nothing hangs off the board), the screws and the glue are recomputed here from the 150 mm
rule and the 0.2 ml per cm, and the list is checked to add up and to take another price.

Run with:  python -m pytest tests/test_speaker_kit.py
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest  # noqa: E402

from volura import speaker_box as sb  # noqa: E402
from volura import speaker_kit as sk  # noqa: E402
from volura.i18n import tr  # noqa: E402
from volura.speaker_drivers import Driver  # noqa: E402

#: a 15" PA woofer with round numbers, as in test_speaker_box
DRV = Driver(name="Test 15", brand="Tested", size_inch=15.0, fs=35.0, qts=0.35, qes=0.4,
             qms=4.7, vas=45.0, sd=800.0, xmax=6.0, re=6.0, le=0.6, pe=400.0, spl=0.0,
             cutout=383.0, frame=395.0, depth=150.0, bolts=8, bolt_circle=375.0, bolt_d=6.0)

VENTED = sb.Design(DRV, box="vented", alignment="manual", vb=60.0, fb=40.0, power=100.0)
SEALED = sb.Design(DRV, box="sealed", alignment="manual", vb=60.0)
MDF = sb.Design(DRV, box="vented", alignment="manual", vb=60.0, fb=40.0, power=100.0,
                material="mdf")

EPS = 1e-6


def overlaps(a, b):
    """True when two placed panels share more than a line of their flat."""
    ax, ay, aw, ah = a[2], a[3], a[0], a[1]
    bx, by, bw, bh = b[2], b[3], b[0], b[1]
    shared_x = min(ax + aw, bx + bw) - max(ax, bx)
    shared_y = min(ay + ah, by + bh) - max(ay, by)
    return shared_x > EPS and shared_y > EPS


def check_board(sheet, sheet_w, sheet_h):
    """Every panel of a packed board lies inside it and none of them lies on another."""
    for i, placed in enumerate(sheet):
        w, h, x, y, _rot = placed
        assert w > 0.0 and h > 0.0
        assert x >= -EPS and y >= -EPS, placed
        assert x + w <= sheet_w + EPS and y + h <= sheet_h + EPS, placed
        for other in sheet[i + 1:]:
            assert not overlaps(placed, other), (placed, other)


def one(rows, item):
    """The row of the shopping list that buys `item`."""
    found = [r for r in rows if r["item"] == item]
    assert len(found) == 1, [r["item"] for r in rows]
    return found[0]


# --------------------------------------------------------------------------
# the packing
# --------------------------------------------------------------------------
def test_four_panels_of_one_by_half_a_sheet_lie_on_one_board():
    """4 panels of 1000 x 500 are two shelves of two on a 2440 x 1220 board."""
    boards = sk.pack([(1000.0, 500.0)] * 4, *sk.SHEETS["2440x1220"])
    assert len(boards) == 1
    assert len(boards[0]) == 4
    check_board(boards[0], *sk.SHEETS["2440x1220"])


def test_five_panels_that_do_not_lie_side_by_side_take_five_boards():
    """5 panels of 1300 x 1200: two of them side by side need 2604 mm, so each board takes
    one and five panels take five boards."""
    boards = sk.pack([(1300.0, 1200.0)] * 5, *sk.SHEETS["2440x1220"])
    assert len(boards) == 5
    for sheet in boards:
        assert len(sheet) == 1
        check_board(sheet, *sk.SHEETS["2440x1220"])


def test_a_square_panel_is_placed_where_it_fits_and_not_where_one_wishes():
    """A 1200 x 1200 panel leaves 1236 mm of board, so two of them do lie side by side
    (1200 + 4 + 1200 = 2404 mm) and five panels take three boards. What is checked is that
    the packer places all of them, inside the board and without one on another."""
    boards = sk.pack([(1200.0, 1200.0)] * 5, *sk.SHEETS["2440x1220"])
    assert sum(len(s) for s in boards) == 5
    assert len(boards) == 3
    for sheet in boards:
        check_board(sheet, *sk.SHEETS["2440x1220"])


def test_a_panel_larger_than_the_board_raises():
    """A panel of 3000 x 100 is longer than any board of the list, turned as well as
    straight, so it cannot be cut at all."""
    with pytest.raises(ValueError) as err:
        sk.pack([(3000.0, 100.0)], *sk.SHEETS["2440x1220"])
    assert "3000" in str(err.value) and "100" in str(err.value)


def test_a_panel_turned_fits_what_straight_does_not():
    """A panel of 1000 x 2000 does not lie across a board of 1220 mm but fits turned along
    its length; a panel of 1250 x 1300 fits no board of the list turned as well as straight."""
    placed = sk.pack([(1000.0, 2000.0)], *sk.SHEETS["2440x1220"])[0][0]
    assert placed[0] == 2000.0 and placed[1] == 1000.0 and placed[4] is True
    with pytest.raises(ValueError):
        sk.pack([(1250.0, 1300.0)], *sk.SHEETS["2440x1220"])


def test_no_panels_and_a_panel_of_the_size_of_the_board():
    """Nothing to cut is no board at all, and a panel that is exactly as large as the board
    takes one board of its own."""
    assert sk.pack([], *sk.SHEETS["2440x1220"]) == []
    boards = sk.pack([(2440.0, 1220.0)], *sk.SHEETS["2440x1220"])
    assert len(boards) == 1 and len(boards[0]) == 1
    check_board(boards[0], *sk.SHEETS["2440x1220"])


def test_the_kerf_is_kept_between_the_panels():
    """Two panels of 1200 touch when the kerf is 0, and a kerf of 40 mm leaves too little
    board for the second one, which goes on a board of its own."""
    tight = sk.pack([(1200.0, 1200.0)] * 2, *sk.SHEETS["2440x1220"], kerf=0.0)
    assert len(tight) == 1 and len(tight[0]) == 2
    wide = sk.pack([(1200.0, 1200.0)] * 2, *sk.SHEETS["2440x1220"], kerf=60.0)
    assert len(wide) == 2 and all(len(s) == 1 for s in wide)


# --------------------------------------------------------------------------
# the boards, the screws and the glue of a cabinet
# --------------------------------------------------------------------------
def test_the_boards_of_a_vented_sub():
    """A vented sub is cut from one board: at least one board, and the offcut is a part of
    it but never all of it."""
    groups = sk.sheets(VENTED)
    assert groups
    for group in groups:
        assert group["sheets"] >= 1
        assert group["used_m2"] > 0.0
        assert 0.0 <= group["waste_pct"] < 100.0
        assert group["material"] == sb.MATERIAL_LABELS["birch"]
    thicknesses = sorted({float(r["thickness"]) for r in sb.cut_list(VENTED)})
    assert sorted(g["thickness"] for g in groups) == thicknesses


def test_the_boards_follow_the_cut_list():
    """The flat of the panels of a group is the flat the cut list asks for, added up over
    what is cut in every panel."""
    for group in sk.sheets(VENTED):
        rows = [r for r in sb.cut_list(VENTED)
                if abs(float(r["thickness"]) - group["thickness"]) < EPS]
        flat = sum(float(r["width"]) * float(r["height"]) * max(1, int(r["qty"]))
                   for r in rows) / 1e6
        assert group["used_m2"] == pytest.approx(flat, rel=1e-6)


def test_an_mdf_cabinet_is_cut_from_mdf():
    """The board of the design is in the text of the list, and it is the board of the MDF
    design that is priced as MDF."""
    assert sk.sheets(MDF)[0]["material"] == sb.MATERIAL_LABELS["mdf"]
    assert sb.MATERIAL_LABELS["mdf"] in " ".join(r["item"] for r in sk.shopping(MDF))


def test_the_screws_are_the_rule_of_150_mm():
    """One screw every 150 mm along the twelve edges of a box of 600 x 400 x 500, and never
    fewer than two on an edge: an edge takes as many whole steps of 150 mm as it holds, and
    there are four edges of each of the three sizes."""
    def per_edge(length):
        return max(2, int(length // sk.SCREW_STEP))

    assert sk.screws(VENTED, outer=(600.0, 400.0, 500.0)) == \
        4 * sum(per_edge(v) for v in (600.0, 400.0, 500.0))
    assert sk.screws(VENTED, outer=(600.0, 400.0, 500.0)) == 36


def test_the_screws_of_a_cabinet_come_from_its_own_cut_list():
    """Left to itself the count takes the three outer sizes of the cut list, and a short edge
    still gets two screws."""
    sizes = sorted({float(r["width"]) for r in sb.cut_list(VENTED)}
                   | {float(r["height"]) for r in sb.cut_list(VENTED)}, reverse=True)[:3]
    assert len(sizes) == 3
    assert sk.screws(VENTED) == 4 * sum(max(2, int(v // sk.SCREW_STEP)) for v in sizes)
    assert sk.screws_per_edge(0.0) == 2
    assert sk.screws_per_edge(100.0) == 2
    assert sk.screws_per_edge(-50.0) == 2


def test_the_glue_is_two_tenths_of_a_millilitre_per_cm():
    """Both faces of a joint take glue, so the twelve edges of a box of 600 x 400 x 500 -
    600 cm of edge in all - take 2 * 600 cm of 0.2 ml, which is 240 ml."""
    edge_cm = 4.0 * sum((600.0, 400.0, 500.0)) / 10.0
    assert edge_cm == 600.0
    assert sk.glue_ml(VENTED, outer=(600.0, 400.0, 500.0)) == pytest.approx(
        sk.GLUE_ML_PER_CM * 2 * edge_cm)
    assert sk.glue_ml(VENTED) > 0.0


# --------------------------------------------------------------------------
# the list
# --------------------------------------------------------------------------
def test_the_list_adds_up():
    """Every row costs what it says it costs and the total is the sum of the rows."""
    rows = sk.shopping(VENTED)
    assert rows
    for r in rows:
        assert set(r) == {"item", "qty", "unit", "unit_price", "total"}
        assert r["qty"] >= 0 and r["unit_price"] >= 0.0
        assert r["total"] == pytest.approx(round(r["qty"] * r["unit_price"], 2))
    assert sk.total(rows) == pytest.approx(round(sum(r["total"] for r in rows), 2))


def test_the_list_holds_every_thing_a_cabinet_needs():
    """Boards, screws, glue, damping, a terminal plate and the drivers, and the drivers are
    the cones of the design and not a fixed one."""
    rows = sk.shopping(VENTED)
    assert one(rows, tr("Screws"))["qty"] == sk.screws(VENTED)
    assert one(rows, tr("Wood glue"))["qty"] >= 1
    assert one(rows, tr("Terminal plate"))["qty"] == 1
    assert one(rows, tr("Drivers"))["qty"] == VENTED.cones
    assert sb.MATERIAL_LABELS["birch"] in rows[0]["item"]


def test_a_sealed_box_buys_fill_and_a_vented_one_lining():
    """A sealed box is filled loosely, so the damping is litres; a vented one is lined, so it
    is square metres of felt."""
    sealed = {r["unit"] for r in sk.shopping(SEALED)}
    vented = {r["unit"] for r in sk.shopping(VENTED)}
    assert tr("litre") in sealed and tr("m2") not in sealed
    assert tr("m2") in vented and tr("litre") not in vented


def test_the_glue_is_whole_bottles():
    """The glue is sold in bottles of 100 ml, so the list buys as many as the millilitres
    ask for and not a part of one."""
    glue = one(sk.shopping(VENTED), tr("Wood glue"))
    ml = sk.glue_ml(VENTED)
    assert glue["qty"] == int(math.ceil(ml / sk.GLUE_BOTTLE_ML))
    assert glue["qty"] * sk.GLUE_BOTTLE_ML >= ml


def test_a_price_of_another_shop_is_taken():
    """`prices` replaces the defaults key by key and leaves the rest alone."""
    rows = sk.shopping(VENTED, prices={"sheet_birch": 120.0, "screw": 0.10})
    assert sk.total(rows) > sk.total(sk.shopping(VENTED))
    screws = one(rows, tr("Screws"))
    assert screws["unit_price"] == 0.10
    assert screws["total"] == pytest.approx(round(screws["qty"] * 0.10, 2))
    assert one(rows, tr("Wood glue"))["unit_price"] == sk.DEFAULT_PRICES["glue_100ml"]


def test_a_board_of_another_size_is_priced_and_packed():
    """The board of the list is the one asked for, and a half sheet costs as much or more."""
    full, half = sk.shopping(VENTED), sk.shopping(VENTED, sheet="1220x610")
    boards = [r for r in half if r["unit"] == tr("sheet")]
    assert boards and all("1220x610" in r["item"] for r in boards)
    assert sk.total(half) >= sk.total(full)


def test_the_list_as_text_is_a_table():
    """A header, one line per thing and the total, with tabs between the columns."""
    rows = sk.shopping(VENTED)
    lines = sk.as_text(rows).split("\n")
    assert len(lines) == len(rows) + 2
    assert lines[0] == "\t".join((tr("Item"), tr("Qty"), tr("Unit"), tr("Unit price"),
                                  tr("Total")))
    assert len(lines[0].split("\t")) == 5
    for line, r in zip(lines[1:-1], rows):
        item, qty, unit, each, sum_ = line.split("\t")
        assert item == r["item"] and unit == r["unit"]
        assert qty == f'{r["qty"]:g}' and each == f'{r["unit_price"]:.2f}'
        assert sum_ == f'{r["total"]:.2f}'
    assert lines[-1].startswith(tr("Total"))
    assert lines[-1].endswith(f"{sk.total(rows):.2f}")


def test_an_empty_list_is_still_a_table():
    """A cabinet of nothing costs nothing and still says so."""
    assert sk.total([]) == 0.0
    lines = sk.as_text([]).split("\n")
    assert len(lines) == 2 and lines[-1].startswith(tr("Total"))


def test_the_boards_are_the_ones_of_the_sheets():
    """The board rows are the boards `sheets` counts, one row per thickness."""
    groups = sk.sheets(VENTED, sheet="2500x1250")
    rows = [r for r in sk.shopping(VENTED, sheet="2500x1250")
            if r["unit"] == tr("sheet")]
    assert len(rows) == len(groups)
    assert [r["qty"] for r in rows] == [g["sheets"] for g in groups]
    assert rows[0]["unit_price"] == sk.DEFAULT_PRICES["sheet_birch"]

def test_the_outer_size_is_the_box_and_not_its_largest_panels():
    """A butt box has no panel as large as the box in two directions, so the edges that are
    screwed and glued are counted from the outer size of the cabinet itself."""
    for design in (VENTED, SEALED, MDF):
        outer = sorted(float(v) for v in sb.cabinet(design)["outer"])
        assert sorted(sk._outer(design)) == pytest.approx(outer)
        assert sk.screws(design) == 4 * sum(sk.screws_per_edge(v) for v in outer)
