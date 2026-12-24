"""Trebuchets: a desk trebuchet for the laser, slotted together from flat parts.

`volura.trebuchet` draws a desk trebuchet: two rails with three crossbars for the base, two
A-frames standing on tabs through the rails, a long arm turning on a dowel axle between
them, a counterweight box hanging on a second dowel that swings freely below the arm and
four washers that keep the arm centred. These tests measure the parts and their places, the
struts of the A-frames, the swing of the arm and the box, what the trebuchet refuses, and
the command end to end: the dialog, the parts on the worksheet and in the model in one undo
step each, and the settings that come back.

Run with:  python -m pytest tests/test_trebuchet.py
"""
import math
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QMenu  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import boxgen, trebuchet  # noqa: E402
from volura.sheet_dialogs import TrebuchetDialog, _mm1  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

ARM = trebuchet.ARM_DEFAULT
RATIO = trebuchet.RATIO_DEFAULT
WIDTH = trebuchet.WIDTH_DEFAULT
T = trebuchet.T_DEFAULT
AXLE = trebuchet.AXLE_DEFAULT
FIT = trebuchet.FIT_DEFAULT


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()            # handle the deferred initial view now
    w.resize(900, 600)
    w.settings.trebuchet_arm = ARM
    w.settings.trebuchet_ratio = RATIO
    w.settings.trebuchet_width = WIDTH
    w.settings.trebuchet_t = T
    w.settings.trebuchet_axle = AXLE
    w.settings.trebuchet_fit = FIT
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


def tri(**kw):
    """The default trebuchet, unless a test says otherwise."""
    return trebuchet.trebuchet(**kw)


def of_kind(made, kind):
    """The panels of one kind, in the order of the trebuchet."""
    return [p for p in made["panels"] if str(p.name) == kind]


def placed(panel):
    """The contour of a panel in the world of the 3D model."""
    return np.asarray(panel.placed(), dtype=float)


def box_panels(made, ears=False):
    """The panels of the counterweight box: all five, or just the two with an ear."""
    label = trebuchet.PANEL_LABELS["box"]
    boxes = [p for p in made["panels"] if str(p.name).startswith(str(label))]
    if ears:
        return [p for p in boxes if len(getattr(p, "holes", ()))]
    return boxes


def world_hole(panel, hole):
    """The centre of one hole of a panel, as (y, z) in the world."""
    M = np.asarray(panel.matrix(), dtype=float)
    q = np.asarray(hole, dtype=float)
    w = (np.column_stack([q, np.zeros(len(q)), np.ones(len(q))]) @ M.T)[:, :3]
    return float(w[:, 1].mean()), float(w[:, 2].mean())


def seg_dists(p, a, b):
    """The distance of every point of `p` to the segment a-b."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ab = b - a
    t = np.clip(((p - a) @ ab) / float(ab @ ab), 0.0, 1.0)
    return np.hypot(*(p - (a + t[:, None] * ab)).T)


def inside(poly, p):
    """Whether every point of `p` lies in the closed polygon `poly`."""
    poly = np.asarray(poly, float)
    x, y = p[:, 0], p[:, 1]
    ins = np.zeros(len(p), dtype=bool)
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        cross = ((y1 > y) != (y0 > y))
        with np.errstate(divide="ignore", invalid="ignore"):
            xin = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
        ins ^= cross & (x < xin)
    return ins


def eroded_components(loop, holes, er, pitch):
    """The grid cells at least `er` from every edge of `loop` and outside every hole, and
    how many connected pieces they form."""
    loop = np.asarray(loop, float)
    lo, hi = loop.min(axis=0) - er - 1, loop.max(axis=0) + er + 1
    us = np.arange(lo[0], hi[0], pitch)
    vs = np.arange(lo[1], hi[1], pitch)
    U, V = np.meshgrid(us, vs)
    P = np.column_stack([U.ravel(), V.ravel()])
    ok = inside(loop, P)
    dmin = np.full(len(P), np.inf)
    n = len(loop)
    for i in range(n):
        dmin = np.minimum(dmin, seg_dists(P, loop[i], loop[(i + 1) % n]))
    for h in holes:
        h = np.asarray(h, float)
        ok &= ~inside(h, P)
        m = len(h)
        for i in range(m):
            dmin = np.minimum(dmin, seg_dists(P, h[i], h[(i + 1) % m]))
    ok &= dmin >= er - 1e-9
    cells = ok.reshape(len(vs), len(us))
    lab = np.zeros(cells.shape, dtype=int)
    cur = 0
    for r in range(len(vs)):
        for c in range(len(us)):
            if cells[r, c] and lab[r, c] == 0:
                cur += 1
                stack = [(r, c)]
                lab[r, c] = cur
                while stack:
                    r0, c0 = stack.pop()
                    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        rr, cc = r0 + dr, c0 + dc
                        if 0 <= rr < len(vs) and 0 <= cc < len(us) and cells[rr, cc] \
                                and lab[rr, cc] == 0:
                            lab[rr, cc] = cur
                            stack.append((rr, cc))
    return cur


def sat(a, b):
    """Whether two polygons overlap (the separating axis theorem)."""
    polys = [np.asarray(a, float), np.asarray(b, float)]
    for poly in polys:
        n = len(poly)
        for i in range(n):
            p0, p1 = poly[i], poly[(i + 1) % n]
            ax = np.array([-(p1[1] - p0[1]), p1[0] - p0[0]])
            ra = [float(q @ ax) for q in polys[0]]
            rb = [float(q @ ax) for q in polys[1]]
            if max(ra) < min(rb) or max(rb) < min(ra):
                return False
    return True


def bar_rects(made, t):
    """The rectangle of every crossbar in the world, as (y, z): the board stands with its
    thickness in y - the face of the contour on the side of the middle - and its height
    in z."""
    out = []
    for bar in of_kind(made, trebuchet.PANEL_LABELS["crossbar"]):
        q = placed(bar)
        y0 = float(q[:, 1].mean())
        z0, z1 = float(q[:, 2].min()), float(q[:, 2].max())
        out.append(np.array([[y0 - t, z0], [y0, z0], [y0, z1], [y0 - t, z1]]))
    return out


def swing_geometry(made):
    """The arm contour, the axle, the hanger hole and the box of a trebuchet, all in the
    (y, z) plane of the world, with the arm horizontal."""
    arm_p = of_kind(made, trebuchet.PANEL_LABELS["arm"])[0]
    frame = of_kind(made, trebuchet.PANEL_LABELS["frame"])[0]
    axle = None
    for hole in frame.holes:
        y, z = world_hole(frame, hole)
        if axle is None or z > axle[1]:
            axle = (y, z)
    arm2d = placed(arm_p)[:, 1:3]
    hanger = min(world_hole(arm_p, h) for h in arm_p.holes)
    boxes = box_panels(made)
    ylo = min(float(placed(b)[:, 1].min()) for b in boxes)
    yhi = max(float(placed(b)[:, 1].max()) for b in boxes)
    zlo = min(float(placed(b)[:, 2].min()) for b in boxes)
    zhi = max(float(placed(b)[:, 2].max()) for b in boxes)
    box = np.array([[ylo, zlo], [yhi, zlo], [yhi, zhi], [ylo, zhi]])
    return arm2d, axle, hanger, box


# ------------------------------------------------------------------ the parts

def test_the_default_trebuchet_has_all_its_parts():
    made = tri()
    assert len(of_kind(made, trebuchet.PANEL_LABELS["rail"])) == 2
    assert len(of_kind(made, trebuchet.PANEL_LABELS["crossbar"])) == 3
    assert len(of_kind(made, trebuchet.PANEL_LABELS["frame"])) == 2
    assert len(of_kind(made, trebuchet.PANEL_LABELS["arm"])) == 1
    assert len(box_panels(made)) == 5
    washers = 2 * trebuchet.washers_per_side(WIDTH, T, FIT)
    assert len(of_kind(made, trebuchet.PANEL_LABELS["washer"])) == washers
    assert len(made["panels"]) == 13 + washers
    w, d, h = made["size"]
    assert w == pytest.approx(WIDTH + 2 * T)
    assert d > ARM                              # the arm reaches past the base
    assert h > trebuchet.PIVOT_F * ARM          # the axle stands over half the arm
    assert made["dowels"] == [("Axle dowel", WIDTH + 2 * T + 4.0),
                              ("Hanger dowel", 0.2 * ARM + 2 * T + 4.0)]
    assert made["note"]


def test_the_axle_stands_where_the_formulas_say():
    made = tri()
    frames = of_kind(made, trebuchet.PANEL_LABELS["frame"])
    rails = of_kind(made, trebuchet.PANEL_LABELS["rail"])
    bars = of_kind(made, trebuchet.PANEL_LABELS["crossbar"])
    # the axle: the hole in the top of an A-frame, 0.55 of the arm above the rails
    zs = [world_hole(frame, hole)[1] for frame in frames for hole in frame.holes]
    assert max(zs) == pytest.approx(trebuchet.RAIL_H + trebuchet.PIVOT_F * ARM)
    # the two A-frames stand centred on the pivot, their feet on the rails
    for frame in frames:
        q = placed(frame)
        assert float(q[:, 1].min()) == pytest.approx(-trebuchet.FOOT_F * ARM, abs=0.2)
        assert float(q[:, 1].max()) == pytest.approx(trebuchet.FOOT_F * ARM, abs=0.2)
    # the rails reach 1.2 of the arm and stand RAIL_H high
    for rail in rails:
        q = placed(rail)
        assert float(q[:, 1].max() - q[:, 1].min()) == pytest.approx(trebuchet.BASE_F * ARM)
        assert float(q[:, 2].max()) == pytest.approx(trebuchet.RAIL_H)
    # the three crossbars: one in the middle, two at 0.4 of the base from it, spanning the
    # width of the base with their tabs flush with the outside of the rails
    y_c = 0.4 * trebuchet.BASE_F * ARM
    got = sorted(float(placed(b)[:, 1].mean()) - 0.5 * T for b in bars)
    assert got == pytest.approx([-y_c, 0.0, y_c])
    for b in bars:
        q = placed(b)
        assert float(np.ptp(q[:, 0])) == pytest.approx(WIDTH + 2 * T)
        assert float(q[:, 2].min()) == pytest.approx(trebuchet.BAR_Z)
        assert float(q[:, 2].max()) == pytest.approx(trebuchet.BAR_Z + trebuchet.BAR_H)


def test_the_arm_turns_at_the_ratio_and_the_box_hangs_from_it():
    made = tri()
    arm_p = of_kind(made, trebuchet.PANEL_LABELS["arm"])[0]
    # the three holes of the arm: the hanger, the axle and the release pin, from the short
    # end to the long one
    holes = sorted((world_hole(arm_p, h)[0], world_hole(arm_p, h)[1],
                    float(np.ptp(np.asarray(h, dtype=float), axis=0).max()))
                   for h in arm_p.holes)
    y_hang, z_hang, _ = holes[0]
    y_axle, z_axle, d_axle = holes[1]
    y_pin, _z_pin, d_pin = holes[2]
    assert (y_axle, z_axle) == pytest.approx((0.0,
                                              trebuchet.RAIL_H + trebuchet.PIVOT_F * ARM))
    assert d_axle == pytest.approx(AXLE + FIT, abs=0.05)
    assert d_pin == pytest.approx(trebuchet.PIN_D + FIT, abs=0.05)
    assert y_pin > y_axle > y_hang
    # the hanger hole stands at least an arm width from the short end and ratio of the
    # arm behind the axle
    r_h = 0.5 * (AXLE + FIT)
    arm_w = max(0.08 * ARM, 3 * T)
    u_lo, u_hi = r_h + 2.0, RATIO * ARM - 2.0 * r_h - 2.0
    u_hang = min(max(u_lo, arm_w), u_hi)
    assert y_hang == pytest.approx(u_hang - RATIO * ARM)
    # the ears of the box hang on the same place: the hanger dowel goes through both
    for side in box_panels(made, ears=True):
        y, z = world_hole(side, side.holes[0])
        assert (y, z) == pytest.approx((y_hang, z_hang))


def test_the_parts_do_not_touch_each_other():
    for kw in ({}, {"arm": 120.0}, {"t": 6.0, "width": 70.0},
               {"arm": 400.0, "width": 110.0}, {"t": 2.0, "axle_d": 3.0, "width": 70.0}):
        made = tri(**kw)
        mans = boxgen.panels_to_manifolds(made["panels"])
        assert len(mans) == len(made["panels"])
        for i in range(len(mans)):
            for j in range(i + 1, len(mans)):
                assert (mans[i] ^ mans[j]).volume() < 1.0, f"{kw}: panels {i} and {j}"


def test_the_frame_struts_are_never_thinner_than_three_sheets():
    # the body of an A-frame - the triangle without the feet tabs, which are joints and
    # not struts - eroded by 1.5 sheet thicknesses stays one connected piece: every strut,
    # the rim of the window and the web over the axle hole are at least 3t across
    for arm in (120.0, 200.0, 400.0):
        for t in (2.0, 3.0, 6.0):
            width = max(WIDTH, 0.2 * arm + 3 * t + trebuchet.PLAY)
            made = tri(arm=arm, t=t, width=width)
            frame = of_kind(made, trebuchet.PANEL_LABELS["frame"])[0]
            loop = np.asarray(frame.points, dtype=float)
            apex = loop[int(np.argmax(loop[:, 1]))]
            body = np.array([[0.0, 2.0 * t], [2.0 * float(apex[0]), 2.0 * t],
                             [float(apex[0]), float(apex[1])]])
            holes = [np.asarray(h, dtype=float) for h in frame.holes]
            assert eroded_components(body, holes, 1.5 * t, 0.25 * t) == 1, (arm, t)


def test_the_box_swings_freely_below_the_arm():
    # the arm turns from horizontal to vertical about the axle while the box hangs
    # straight down from the hanger: neither the arm nor the box may touch a crossbar
    for kw in ({}, {"arm": 120.0}, {"arm": 400.0, "width": 110.0},
               {"arm": 400.0, "ratio": 0.4, "width": 110.0}, {"t": 6.0, "width": 70.0},
               {"t": 2.0, "axle_d": 3.0, "width": 70.0}):
        made = tri(**kw)
        t = float(kw.get("t", T))
        bars = bar_rects(made, t)
        arm2d, axle, hanger, box = swing_geometry(made)
        for deg in np.arange(0.0, 90.1, 2.0):
            th = math.radians(float(deg))
            co, si = math.cos(th), math.sin(th)
            rot = np.column_stack([arm2d[:, 0] * co - (arm2d[:, 1] - axle[1]) * si,
                                   axle[1] + arm2d[:, 0] * si
                                   + (arm2d[:, 1] - axle[1]) * co])
            hy = axle[0] + (hanger[0] - axle[0]) * co - (hanger[1] - axle[1]) * si
            hz = axle[1] + (hanger[0] - axle[0]) * si + (hanger[1] - axle[1]) * co
            moved = box + np.array([hy - hanger[0], hz - hanger[1]])
            for shape in (rot, moved):
                for bar in bars:
                    assert not sat(shape, bar), f"{kw}: the arm or the box at {deg:.0f}°"


def test_the_axle_rises_when_the_box_would_not_clear_the_crossbars():
    made = tri(arm=400.0, ratio=0.4, width=110.0)
    assert "higher" in made["note"]
    frame = of_kind(made, trebuchet.PANEL_LABELS["frame"])[0]
    axle_z = max(world_hole(frame, h)[1] for h in frame.holes)
    assert axle_z > trebuchet.RAIL_H + trebuchet.PIVOT_F * 400.0
    # with the arm vertical the box hangs lowest: it still clears the crossbars, whose
    # tops stand at BAR_Z + BAR_H
    _arm2d, axle, hanger, box = swing_geometry(made)
    drop = axle[0] - hanger[0]                    # the hanger behind the axle
    low = float(box[:, 1].min()) - drop           # the bottom of the box, arm vertical
    assert low > trebuchet.BAR_Z + trebuchet.BAR_H
    assert tri()["note"] == "The counterweight box swings freely below the arm"


def test_the_trebuchet_refuses_what_it_cannot_cut():
    with pytest.raises(ValueError) as got:
        tri(arm=100.0)
    assert "120" in str(got.value)
    with pytest.raises(ValueError) as got:
        tri(arm=500.0)
    assert "400" in str(got.value)
    with pytest.raises(ValueError) as got:
        tri(ratio=0.5)
    assert "0.15" in str(got.value) and "0.4" in str(got.value)
    with pytest.raises(ValueError) as got:
        tri(t=7.0)
    assert "2" in str(got.value) and "6" in str(got.value)
    with pytest.raises(ValueError) as got:
        tri(axle_d=11.0)
    assert "3" in str(got.value) and "10" in str(got.value)
    with pytest.raises(ValueError) as got:
        tri(fit=0.6)
    assert "0.5" in str(got.value)
    # a base too narrow for the box to swing in between
    with pytest.raises(ValueError) as got:
        tri(width=30.0)
    assert "wider" in str(got.value)
    # an arm too short for the axle and hanger holes at the counterweight end
    with pytest.raises(ValueError) as got:
        tri(arm=120.0, ratio=0.15, axle_d=10.0, fit=0.5)
    assert "too short" in str(got.value)
    # a base wider than the washers can sensibly fill
    with pytest.raises(ValueError) as got:
        tri(width=trebuchet.WIDTH_MAX + 1.0)
    assert "wide inside" in str(got.value)
    # the borders of every range are fine, and a big trebuchet comes out
    assert tri(arm=120.0, ratio=0.15, t=2.0, axle_d=3.0, fit=0.0, width=70.0)
    big = tri(arm=400.0, ratio=0.4, t=6.0, axle_d=10.0, fit=0.5, width=200.0)
    assert len(big["panels"]) == 13 + 2 * trebuchet.washers_per_side(200.0, 6.0, 0.5)
    assert big["dowels"][0][1] > 200.0 + 4.0


def test_the_washers_keep_the_arm_centred_between_the_frames():
    made = tri()
    washers = of_kind(made, trebuchet.PANEL_LABELS["washer"])
    n = trebuchet.washers_per_side(WIDTH, T, FIT)
    assert len(washers) == 2 * n
    frame = of_kind(made, trebuchet.PANEL_LABELS["frame"])[0]
    axle_z = max(world_hole(frame, h)[1] for h in frame.holes)
    xs = []
    for w in washers:
        q = placed(w)
        xs.append(float(q[:, 0].mean()))
        # a ring on the axle: its hole is the axle, its outside 2.5 times the axle
        assert float(q[:, 1].max() - q[:, 1].min()) == pytest.approx(2.5 * AXLE, abs=0.2)
        assert float(q[:, 2].mean()) == pytest.approx(axle_z, abs=0.2)
        assert len(w.holes) == 1
        h = np.asarray(w.holes[0], dtype=float)
        assert float(np.ptp(h, axis=0).max()) == pytest.approx(AXLE + FIT, abs=0.05)
    # a stack on either side of the arm, washer against washer, between arm and frames
    xs.sort()
    # (a washer is drawn at its face towards -x, so its x is that face)
    assert xs[:n] == pytest.approx([-(0.5 * T + FIT + (k + 1) * T) for k in range(n)][::-1])
    assert xs[n:] == pytest.approx([0.5 * T + FIT + k * T for k in range(n)])
    # none of them touches the arm, and the stack stays within the frames
    assert min(abs(x) for x in xs) >= 0.5 * T + FIT - 1e-9
    assert max(abs(x) for x in xs) < 0.5 * WIDTH


@pytest.mark.parametrize("width", [WIDTH, 70.0, 120.0, 200.0])
def test_the_arm_cannot_slide_the_box_into_a_frame(width):
    # the washers fill the axle up to the frames, so the arm - and the box that hangs
    # from it - can slide at most a sheet plus a millimetre sideways, and the box then
    # still keeps clear of the frames and the side beams
    made = tri(width=width)
    faces = [float(placed(w)[:, 0].mean()) for w in of_kind(made, trebuchet.PANEL_LABELS["washer"])]
    outer = max(max(faces) + T, -min(faces))    # the outer faces of the two stacks
    play = 0.5 * width - outer
    assert 0.0 < play <= T + 1.0 + 1e-9
    box_half = max(float(np.abs(placed(p)[:, 0]).max()) for p in box_panels(made))
    assert box_half + play + FIT < 0.5 * width


def test_the_box_is_an_open_box_with_ears_on_its_two_sides():
    made = tri()
    boxes = box_panels(made)
    assert len(boxes) == 5
    sides = box_panels(made, ears=True)
    assert len(sides) == 2
    arm_p = of_kind(made, trebuchet.PANEL_LABELS["arm"])[0]
    arm_w = max(0.08 * ARM, 3 * T)
    e_h = 0.5 * arm_w + 4.0
    for side in sides:
        # the ear: a bump above the rim with the hanger hole in it
        q = placed(side)
        assert len(side.holes) == 1
        _y, z = world_hole(side, side.holes[0])
        assert float(q[:, 2].max()) > z                  # the ear rises over the hole
        # the rim of the side hangs below the arm: e_h under the hole, and the arm half
        # a width under its axle
        assert z - e_h < float(placed(arm_p)[:, 2].min())
        h = np.asarray(side.holes[0], dtype=float)
        assert float(np.ptp(h, axis=0).max()) == pytest.approx(AXLE + FIT, abs=0.05)
    for plain in [p for p in boxes if p not in sides]:
        assert not getattr(plain, "holes", ())           # bottom, front and back are plain
    for b in boxes:
        assert float(placed(b)[:, 2].min()) > 0.0        # the box hangs above the ground


def test_the_parts_lie_out_on_the_worksheet():
    made = tri()
    arr = np.vstack([np.asarray(loop, dtype=float) for loop in made["cut"]])
    assert float(arr[:, 0].min()) == pytest.approx(0.0)
    assert float(arr[:, 1].min()) == pytest.approx(0.0)
    # every part lies out as one loop with its holes as loops of their own
    assert len(made["parts"]) == len(made["panels"])
    assert sum(1 + len(part["holes"]) for part in made["parts"]) == len(made["cut"])
    wide = 0.0
    for part in made["parts"]:
        assert part["name"]
        assert any(np.array_equal(q, part["loop"]) for q in made["cut"]), "a part is missing"
        for hole in part["holes"]:
            assert any(np.array_equal(q, hole) for q in made["cut"]), "a hole is missing"
        loop = np.asarray(part["loop"], dtype=float)
        wide = max(wide, float(np.ptp(loop[:, 0])))
    # the layout is no wider than a sheet, next to the widest part
    assert float(arr[:, 0].max()) <= max(trebuchet.CUT_MAX, wide) + 1e-6
    for arm in (120.0, 400.0):
        made = tri(arm=arm, width=max(WIDTH, 0.2 * arm + 4 * T + trebuchet.PLAY))
        arr = np.vstack([np.asarray(loop, dtype=float) for loop in made["cut"]])
        wide = max(float(np.ptp(np.asarray(p["loop"], float)[:, 0])) for p in made["parts"])
        assert float(arr[:, 0].max()) <= max(trebuchet.CUT_MAX, wide) + 1e-6


# ------------------------------------------------------------------ in the window

def test_the_trebuchet_follows_the_marble_run_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Trebuchet") == labels.index("Marble Run") + 1


def test_the_command_puts_the_parts_on_the_worksheet_in_one_undo_step(win, monkeypatch):
    seen = {}

    def fill(dlg):
        seen["title"] = dlg.windowTitle()
        seen["start"] = (dlg.arm.value(), dlg.ratio.value(), dlg.width.value(),
                         dlg.thickness.value(), dlg.axle.value(), dlg.fit.value())
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    made = tri()
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.trebuchet_dialog()
    assert seen["title"] == "Trebuchet"
    assert seen["start"] == (ARM, RATIO, WIDTH, T, AXLE, FIT)
    assert added, "the command added nothing"
    assert len(win.doc.undo_stack) == steps + 1, "the trebuchet is not one undo step"
    sheet = win.doc.sheet
    cut = sheet.default_layer("cut")
    cut_paths = [p for p in added if p.layer == cut]
    # the outlines and the holes of every part, and nothing else
    assert len(cut_paths) == len(made["cut"])
    assert all(p.closed and p.filled for p in added)
    assert all(p.src for p in added), "every part keeps its source number"
    assert {p.src for p in added} == set(range(1, len(made["parts"]) + 1))
    assert all(p in win.sheet_view.selected_paths() for p in added), "nothing is selected"
    assert f"{13 + 2 * trebuchet.washers_per_side(WIDTH, T, FIT)} parts" in win.hint.text()
    assert "Axle dowel 70 mm" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before, "one undo step does not undo all"


def test_the_command_places_the_trebuchet_in_the_model(win, monkeypatch):
    def fill(dlg):
        dlg.to_model.click()
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    before = list(win.doc.groups)
    groups = win.trebuchet_dialog()
    parts = 13 + 2 * trebuchet.washers_per_side(WIDTH, T, FIT)
    assert groups and len(groups) == parts, "every part of the trebuchet is its own group"
    assert win.mode == "3d"
    assert all(str(g.name).startswith("Trebuchet - ") for g in groups)
    assert [g for g in win.doc.groups if g not in before] == groups
    assert f"{13 + 2 * trebuchet.washers_per_side(WIDTH, T, FIT)} parts" in win.hint.text()
    assert "placed in the model" in win.hint.text()
    win.doc.undo()
    assert win.doc.groups == before, "one undo step does not undo all"


def test_the_command_fills_the_gaps_of_an_empty_options_dict(win):
    spec = win.trebuchet_spec_from(None)
    assert spec == {"arm": ARM, "ratio": RATIO, "width": WIDTH, "t": T,
                    "axle_d": AXLE, "fit": FIT}
    spec = win.trebuchet_spec_from({"arm": 300.0})
    assert spec["arm"] == 300.0 and spec["ratio"] == RATIO and spec["t"] == T


def test_the_settings_come_back(win, monkeypatch):
    seen = {}

    def fill(dlg):
        dlg.arm.setValue(250.0)
        dlg.ratio.setValue(0.3)
        dlg.width.setValue(80.0)
        dlg.thickness.setValue(4.0)
        dlg.axle.setValue(8.0)
        dlg.fit.setValue(0.2)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.trebuchet_dialog()
    s = app_module.Settings()
    assert s.trebuchet_arm == 250.0 and s.trebuchet_ratio == 0.3
    assert s.trebuchet_width == 80.0 and s.trebuchet_t == 4.0
    assert s.trebuchet_axle == 8.0 and s.trebuchet_fit == 0.2

    def look(dlg):
        seen["start"] = (dlg.arm.value(), dlg.ratio.value(), dlg.width.value(),
                         dlg.thickness.value(), dlg.axle.value(), dlg.fit.value())
        return QDialog.Rejected

    monkeypatch.setattr(app_module.QDialog, "exec", look)
    assert win.trebuchet_dialog() is None
    assert seen["start"] == (250.0, 0.3, 80.0, 4.0, 8.0, 0.2), seen


def test_the_dialog_says_how_many_parts_and_which_dowels_it_needs(win):
    dlg = TrebuchetDialog(win)
    made = tri()
    w, d, h = made["size"]
    n = 13 + 2 * trebuchet.washers_per_side(WIDTH, T, FIT)
    first = (f"{n} parts, {_mm1(w)} × {_mm1(d)} × {_mm1(h)} mm, "
             f"Axle dowel {_mm1(70.0)} mm and Hanger dowel {_mm1(50.0)} mm")
    assert dlg.note.text().splitlines()[0] == first
    assert dlg.note.text().splitlines()[1] == made["note"]
    assert dlg.to_sheet.isEnabled() and dlg.to_model.isEnabled()
    dlg.width.setValue(100.0)
    QCoreApplication.processEvents()
    assert dlg.note.text().splitlines()[0] != first
    dlg.close()


def test_the_dialog_shows_what_is_wrong(win):
    from volura import theme
    dlg = TrebuchetDialog(win)
    # the arm is kept between 120 and 400 mm
    assert dlg.arm.minimum() == pytest.approx(120.0)
    assert dlg.arm.maximum() == pytest.approx(400.0)
    dlg.arm.setValue(100.0)
    assert dlg.arm.value() == pytest.approx(120.0), "the arm is not kept in range"
    # a base too narrow for the box: the line says so and nothing can be placed
    dlg.width.setValue(30.0)
    assert "wider" in dlg.note.text()
    assert theme.color("invalid") in dlg.note.styleSheet()
    assert not dlg.to_sheet.isEnabled() and not dlg.to_model.isEnabled()
    dlg.width.setValue(WIDTH)
    assert dlg.to_sheet.isEnabled() and dlg.to_model.isEnabled()
    assert theme.color("invalid") not in dlg.note.styleSheet()
    dlg.close()


def test_the_preview_draws_the_trebuchet_and_the_parts(win):
    dlg = TrebuchetDialog(win)
    dlg.preview.setFixedSize(480, 300)
    dlg.show()
    QCoreApplication.processEvents()
    img = dlg.preview.grab().toImage()
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    ink = int(np.count_nonzero(a[:, :, :3].min(axis=2) < 200))
    assert ink > 500, "the preview drew nothing"
    dlg.width.setValue(100.0)
    QCoreApplication.processEvents()
    img = dlg.preview.grab().toImage()
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    more = int(np.count_nonzero(a[:, :, :3].min(axis=2) < 200))
    assert more > 200, "the preview drew nothing after a change"
    assert more != ink, "the preview did not change with the trebuchet"
    dlg.close()


def test_the_preview_side_view_starts_at_the_left_edge(win):
    # the trebuchet is centred on y=0, so the side view spans the whole left half of the
    # preview; a projection that forgets lo[0] shifts it right and leaves the left edge empty
    dlg = TrebuchetDialog(win)
    dlg.preview.setFixedSize(480, 300)
    dlg.show()
    QCoreApplication.processEvents()
    img = dlg.preview.grab().toImage()
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    ink = a[:, :, :3].min(axis=2) < 200
    cols = np.nonzero(ink.any(axis=0))[0]
    assert len(cols), "the preview drew nothing"
    assert cols[0] < 0.2 * img.width(), "the side view is shifted right"
    dlg.close()


def test_the_part_names_follow_the_language_picked_after_import():
    from volura import i18n
    old = i18n.language()
    try:
        i18n.set_language("en")
        names = [str(p.name) for p in tri()["panels"]]
        assert names[:2] == ["Side beam", "Side beam"]
        assert names[2:5] == ["Crossbar"] * 3
        assert names[5:7] == ["A-frame"] * 2
        assert names[7] == "Arm"
        assert all(n.startswith("Counterweight box - ") for n in names[8:13])
        assert names[13:] == ["Washer"] * (len(names) - 13) and len(names) > 13
        i18n.set_language("nl")
        names = [str(p.name) for p in tri()["panels"]]
        assert names[:2] == ["Zijbalk", "Zijbalk"]
        assert names[2:5] == ["Dwarslat"] * 3
        assert names[5:7] == ["Bok"] * 2
        assert names[7] == "Arm"
        assert all(n.startswith("Contragewichtbak - ") for n in names[8:13])
        assert names[13:] == ["Ringetje"] * (len(names) - 13)
    finally:
        i18n.set_language(old or "en")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))