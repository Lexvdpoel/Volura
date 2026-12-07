"""What a cabinet costs to build: the boards, the screws, the glue and the damping.

``speaker_box`` says what to cut; this says what to buy. A cabinet is a handful of butt
joints in one board, so the shopping list follows from three numbers: the panels of the cut
list laid out on a board, the twelve edges of the box - which decide the screws and the glue
alike - and the damping the box asks for. Everything here is arithmetic on the design: no Qt,
no scene, no file, so the numbers can be put in a table or a mail without opening the
cabinet dialog first.

The packing is a shelf packer written here on purpose and not the nesting of
``volura.nesting``. A panel is a rectangle of one straight grain that may be turned a quarter
turn, and a packer that walks down the board answers that at once, for any board, without a
search. It is not optimal - the offcuts stay in strips at the end of a shelf - but the
question is what to buy, and a board too many costs less than a nesting run that thinks for a
minute on a cabinet that is cut in an afternoon.

Run with:  python -m pytest tests/test_speaker_kit.py
"""
import math

from .i18n import tr
from .speaker_box import MATERIAL_LABELS, cut_list, damping

#: the boards the shop sells, in mm: the two full sheets and the half sheet
SHEETS = {"2440x1220": (2440, 1220), "2500x1250": (2500, 1250), "1220x610": (1220, 610)}
#: mm, the gap the packer leaves between two panels: the tooth of the saw
KERF = 4.0
#: mm, how far apart the screws stand along an edge of the box
SCREW_STEP = 150.0
#: ml of wood glue per cm of glued edge; a joint takes glue on both of its faces, so an edge
#: of L cm is 2 * L cm of glue
GLUE_ML_PER_CM = 0.2
GLUE_FACES = 2
#: ml, the bottle the glue is sold in
GLUE_BOTTLE_ML = 100.0

#: what a thing costs where the module is written down, in euro; `shopping` takes any other
#: price the user pays, and `driver` is 0 because most people build with drivers they have
DEFAULT_PRICES = {"sheet_birch": 95.0, "sheet_mdf": 35.0, "screw": 0.05,
                  "glue_100ml": 1.50, "fill_litre": 0.60, "lining_m2": 12.0,
                  "terminal": 8.0, "driver": 0.0}

#: mm, a hair under half a thousandth: the comparisons of the packer are on millimetres that
#: came out of a rounding and should not fail on 2440.0000001
EPS = 1e-6


def pack(rects, sheet_w, sheet_h, kerf=KERF):
    """Lay rectangles out on boards of ``sheet_w`` x ``sheet_h``, a shelf at a time.

    The panels go in by their height, tallest first; every shelf is filled from the left
    until the next panel no longer fits in its width. A panel that no longer fits as it lies
    but does fit turned is turned; one that fits neither way opens a shelf below, or a board
    of its own when the board is full. The way it lies is preferred to the turned way, because
    a turned panel makes the shelf as deep as its own width for all the panels after it.

    ``rects`` is a list of (width, height) in mm. The answer is one entry per board, each a
    list of placed (w, h, x, y, rotated), where x and y are the lower left corner of that
    panel on that board and ``rotated`` says whether it was turned. A panel that is larger
    than the board turned as well as straight raises ValueError: no packing can cut it.
    """
    sheet_w, sheet_h = float(sheet_w), float(sheet_h)
    kerf = max(0.0, float(kerf))
    pieces = sorted(((float(w), float(h)) for w, h in rects), key=lambda p: (-p[1], -p[0]))
    out = []
    cur = []
    y = row_h = x = 0.0
    for w, h in pieces:
        ways = [o for o in ((w, h, False), (h, w, True))
                if o[0] <= sheet_w + EPS and o[1] <= sheet_h + EPS]
        if not ways:
            raise ValueError(tr("The panel {w} x {h} mm is larger than the sheet.")
                             .format(w=f"{w:g}", h=f"{h:g}"))
        pick = None
        if cur:
            pick = next((o for o in ways
                         if o[1] <= row_h + EPS and x + o[0] <= sheet_w + EPS), None)
        if pick is None:
            top = 0.0 if not cur else y + row_h + kerf
            room = [o for o in ways if top + o[1] <= sheet_h + EPS]
            if not room:
                out.append(cur)                    # this board is full
                cur, top = [], 0.0
                room = ways
            pick = room[0]
            y, row_h, x = top, pick[1], 0.0
        pw, ph, rot = pick
        cur.append((pw, ph, x, y, rot))
        x += pw + kerf
    if cur:
        out.append(cur)
    return out


def _outer(design):
    """The three outer sizes of the box in mm, width, depth and height, as `speaker_box.cabinet`
    works them out. The panels of the cut list are not enough for this: a butt box has the front
    between the sides and the sides between the top and the bottom, so no panel is as large as
    the box in two directions at once. A design whose cabinet cannot be worked out falls back
    on the largest sizes of its panels; one without panels has no outer size at all."""
    try:
        from .speaker_box import cabinet
        outer = [float(v) for v in cabinet(design)["outer"]][:3]
        if len(outer) == 3 and all(v > 0.0 for v in outer):
            return outer
    except Exception:                       # a design the cabinet refuses: the panels then
        pass
    sizes = []
    for row in cut_list(design):
        for value in (row["width"], row["height"]):
            value = float(value)
            if value > 0.0 and value not in sizes:
                sizes.append(value)
    sizes.sort(reverse=True)
    sizes = sizes[:3]
    while sizes and len(sizes) < 3:
        sizes.append(sizes[-1])
    return sizes


def _material(design):
    """The board of this design as the shop calls it; a design of an unknown board keeps its
    own name rather than falling back on birch, which would price it wrong."""
    key = str(getattr(design, "material", "") or "birch")
    return MATERIAL_LABELS.get(key, key)


def sheets(design, sheet="2440x1220", kerf=KERF):
    """How many boards of ``sheet`` the panels of this design need, per board thickness.

    The cut list is grouped by thickness - a cabinet of two thicknesses buys two boards - and
    every panel of a group is laid out on the board, ``qty`` times over. ``used_m2`` is the
    flat of the panels themselves and ``waste_pct`` the part of the boards that stays as
    offcut, so one small panel in a full board is near 100 and a well cut cabinet near 20.
    """
    board_w, board_h = (float(v) for v in SHEETS[sheet])
    groups = {}
    for row in cut_list(design):
        groups.setdefault(float(row["thickness"]), []).append(row)
    label = _material(design)
    out = []
    for thickness in sorted(groups):
        rects = []
        for row in groups[thickness]:
            rects += [(float(row["width"]), float(row["height"]))] * max(0, int(row["qty"]))
        packed = pack(rects, board_w, board_h, kerf) if rects else []
        used = sum(w * h for w, h in rects) / 1e6
        bought = len(packed) * board_w * board_h / 1e6
        out.append({"thickness": thickness, "material": label, "sheets": len(packed),
                    "used_m2": used,
                    "waste_pct": 100.0 * (1.0 - used / bought) if bought > 0.0 else 0.0})
    return out


def screws_per_edge(length):
    """Screws along one edge of ``length`` mm: as many whole steps of `SCREW_STEP` as it
    holds, and never fewer than two, so that a short edge still holds its panel at both ends."""
    return max(2, int(max(0.0, float(length)) // SCREW_STEP))


def screws(design, outer=None):
    """How many screws close this box: one every 150 mm along every edge where two panels meet.

    A butt joint is held by screws along its edge, and a box of six panels has twelve such
    edges - four of the width, four of the height and four of the depth - so the three outer
    sizes are enough to count them. ``outer`` gives those three sizes in mm and defaults to
    what the cut list says (see `_outer`); the bracing and the port walls are left out, they
    are glued and screwed to the box and take a screw or two more than this counts.
    """
    sizes = [float(v) for v in outer] if outer is not None else _outer(design)
    return 4 * sum(screws_per_edge(v) for v in sizes)


def glue_ml(design, outer=None):
    """Millilitre of wood glue to close this box.

    0.2 ml for every cm of glued edge, and both faces of a joint take glue, so the twelve
    edges of the box count twice. As with `screws`, ``outer`` gives the three outer sizes in
    mm and defaults to what the cut list says.
    """
    sizes = [float(v) for v in outer] if outer is not None else _outer(design)
    edge_cm = sum(4.0 * v for v in sizes) / 10.0
    return GLUE_ML_PER_CM * GLUE_FACES * edge_cm


def shopping(design, prices=None, sheet="2440x1220"):
    """What to buy for this cabinet, one row per thing, as
    ``{"item", "qty", "unit", "unit_price", "total"}``.

    The boards follow from `sheets` - one row per board thickness, with the material in the
    text - and then the screws, the glue in bottles of 100 ml, the damping the box asks for
    (litres of fill for a sealed box, square metres of lining for a lined one), one terminal
    plate and the drivers of the design. Everything is rounded up to what the shop sells:
    whole boards, whole screws, whole bottles and whole litres of fill; the lining is a sheet
    that is cut to size and is priced by the square metre as it comes.

    ``prices`` overrides `DEFAULT_PRICES` key by key, so a shop that charges differently can
    be filled in without touching the module.
    """
    price = dict(DEFAULT_PRICES)
    price.update(prices or {})
    key = str(getattr(design, "material", "") or "birch")
    board_key = "sheet_mdf" if key == "mdf" else "sheet_birch"
    rows = []

    def add(item, qty, unit, each):
        rows.append({"item": item, "qty": qty, "unit": unit, "unit_price": float(each),
                     "total": round(qty * float(each), 2)})

    for group in sheets(design, sheet):
        add(tr("{material} board, sheet {sheet} mm").format(material=group["material"],
                                                           sheet=sheet),
            group["sheets"], tr("sheet"), price[board_key])
    add(tr("Screws"), screws(design), tr("piece"), price["screw"])
    bottles = int(math.ceil(glue_ml(design) / GLUE_BOTTLE_ML))
    add(tr("Wood glue"), bottles, tr("bottle of 100 ml"), price["glue_100ml"])
    damp = damping(design)
    if damp["kind"] == "fill":
        add(tr("Damping fill"), int(math.ceil(float(damp["litres"]))), tr("litre"),
            price["fill_litre"])
    elif float(damp["area"]) > 0.0:
        add(tr("Lining"), round(float(damp["area"]), 2), tr("m2"), price["lining_m2"])
    add(tr("Terminal plate"), 1, tr("piece"), price["terminal"])
    add(tr("Drivers"), int(getattr(design, "cones", 1) or 1), tr("piece"), price["driver"])
    return rows


def total(rows):
    """What the list of `shopping` costs, in euro."""
    return round(sum(float(r["total"]) for r in rows), 2)


def as_text(rows):
    """The list as text: a header, one line per thing and the total, a tab between the
    columns, so it is a table in a spreadsheet as well as in a mail."""
    head = (tr("Item"), tr("Qty"), tr("Unit"), tr("Unit price"), tr("Total"))
    lines = ["\t".join(head)]
    for r in rows:
        lines.append("\t".join((str(r["item"]), f'{r["qty"]:g}', str(r["unit"]),
                                f'{r["unit_price"]:.2f}', f'{r["total"]:.2f}')))
    lines.append(f'{tr("Total")}\t\t\t{total(rows):.2f}')
    return "\n".join(lines)