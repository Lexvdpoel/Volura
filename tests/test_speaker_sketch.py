"""The sketches of the speaker cabinet types beside and under the cabinet type of the dialog.

Every kind the dialog offers has its own picture, drawn and not blank, different from the
others, in the light and in the dark theme; the combo box carries the small ones and the
large one follows what is chosen. The large one is a cut through the middle of the box, so the
plate of a passive radiator is only drawn whole where that cut meets it; the holes of the
panels behind the cut are drawn dashed, where they stand.

Run with:  python -m pytest tests/test_speaker_sketch.py
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QRectF, QSize  # noqa: E402
from PySide6.QtGui import QColor, QImage, QPainter  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from volura import speaker_box as sb, speaker_dialogs, speaker_sketch as sk, theme  # noqa: E402
from volura.speaker_drivers import find_radiator, known_drivers  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

#: the wood of the light theme
WOOD = "#b9844f"


def light(monkeypatch):
    """the colour the helpers below look for is that of the light theme"""
    monkeypatch.setattr(theme, "is_dark", lambda app=None: False)


def picture(kind: str, dark: bool, monkeypatch) -> np.ndarray:
    monkeypatch.setattr(theme, "is_dark", lambda app=None: dark)
    img = QImage(200, 160, QImage.Format_RGB32)
    img.fill(QColor("#808080"))
    p = QPainter(img)
    sk.draw(p, QRectF(0, 0, 200, 160), kind)
    p.end()
    ptr = img.constBits()
    return np.frombuffer(ptr, dtype=np.uint8, count=img.sizeInBytes()).reshape(160, 200, 4).copy()


@pytest.mark.parametrize("dark", (False, True))
def test_every_cabinet_type_has_a_picture_of_its_own(dark, monkeypatch):
    shots = {kind: picture(kind, dark, monkeypatch) for kind in sk.KINDS}
    for kind, a in shots.items():
        colours = len(np.unique(a.reshape(-1, 4), axis=0))
        assert colours > 20, f"{kind} is drawn, not blank"
    kinds = list(shots)
    for i, a in enumerate(kinds):
        for b in kinds[i + 1:]:
            differ = np.mean(np.any(shots[a] != shots[b], axis=2))
            assert differ > 0.03, f"{a} and {b} look alike"


def test_the_icons_and_the_widget():
    for kind in sk.KINDS:
        assert not sk.icon(kind).isNull()
    w = sk.CabinetSketch()
    w.set_kind("nonsense")
    assert w.kind == "vented"                    # an unknown kind falls back on the usual one
    w.set_kind("tapped_horn")
    assert w.kind == "tapped_horn"
    w.resize(240, 130)
    assert not w.grab().isNull()


def test_the_dialog_shows_every_type_with_its_picture_and_the_chosen_one_under_it():
    dlg = speaker_dialogs.SpeakerCabinetDialog(None)
    dlg._leave = lambda: None                    # nothing of this goes into the settings
    try:
        assert dlg.box.iconSize() == QSize(40, 32)
        for i in range(dlg.box.count()):
            assert not dlg.box.itemIcon(i).isNull(), dlg.box.itemText(i)
        for i in range(dlg.box.count()):
            dlg.box.setCurrentIndex(i)
            assert dlg.box_sketch.kind == str(dlg.box.itemData(i))
    finally:
        dlg._pieces_timer.stop()
        dlg.deleteLater()


def test_the_large_sketch_follows_the_design_and_the_port_page_only_shows_with_a_port():
    dlg = speaker_dialogs.SpeakerCabinetDialog(None)
    dlg._leave = lambda: None                    # nothing of this goes into the settings
    try:
        def choose(box, top_box=None):
            dlg.box.setCurrentIndex(dlg.box.findData(box))
            if top_box is not None:
                dlg.top_box.setCurrentIndex(dlg.top_box.findData(top_box))
            dlg._recompute()
            dlg._enable_fields()
            return dlg.tabs.isTabVisible(dlg._port_tab)

        assert choose("vented") and dlg.box_sketch.design is not None
        assert dlg.box_sketch.kind == "vented"
        assert not choose("sealed"), "a sealed box has no port to set"
        assert not choose("tapped_horn") and dlg.box_sketch.kind == "tapped_horn"
        assert choose("top", "vented"), "the woofer box of a top can have its port"
        assert not choose("top", "sealed")
        assert dlg.box_sketch.kind == "top"
        dlg.box_sketch.resize(260, 180)
        assert not dlg.box_sketch.grab().isNull()
    finally:
        dlg._pieces_timer.stop()
        dlg.deleteLater()


# ------------------------------------------------------------------ the radiator in the cut

def pr_design(side: str = "front", name: str = "DS215-PR"):
    """a passive box with a radiator of the library in the panel `side`"""
    rad = find_radiator(name)
    drv = next(d for d in known_drivers() if d.kind == "sub")
    raw = sb.Design(drv, box="passive", alignment="manual", vb=45.0,
                    pr_sd=rad.sd * 1e-4, pr_mms=rad.mms, pr_vas=rad.vas, pr_qms=rad.qms,
                    pr_xmax=rad.xmax, pr_side=side, pr_model=rad.name, pr_cutout=rad.cutout,
                    pr_frame=rad.frame, pr_depth=rad.depth, pr_bolts=rad.bolts,
                    pr_bolt_circle=rad.bolt_circle, pr_bolt_d=rad.bolt_d)
    return raw.with_(pr_added=sb.pr_added_for(raw, 40.0))


def front_wall_colour(design, v: float) -> str:
    """the colour half way through the front wall, at the height `v` of the section: wood where
    the wall stands, the plate or the air of the box where the cut meets a hole"""
    cab = sb.cabinet(design)
    d = cab["design"]
    _bw, D, H = (float(x) for x in cab["inner"])
    t = float(cab["thickness"])
    r = float(getattr(d, "recess", 0.0))
    rect = QRectF(0, 0, 320, 240)
    img = QImage(320, 240, QImage.Format_RGB32)
    img.fill(QColor("#808080"))
    p = QPainter(img)
    sk.draw_design(p, rect, design)
    p.end()
    pt = sk._View(rect, -t - r, D + t, -t, H + t).pt(-0.5 * t, v)
    return img.pixelColor(int(round(pt.x())), int(round(pt.y()))).name()


def test_the_plate_is_drawn_in_the_panel_the_radiator_stands_in(monkeypatch):
    """The picture is a cut through the middle of the box, so it only meets the plate of a
    radiator in the baffle; one in the back or in a side leaves the front wall whole."""
    light(monkeypatch)
    front = pr_design("front")
    v = sb.BAFFLE_MARGIN + 0.5 * sb.radiator_shape(front)["od"]     # the band of a front plate
    assert front_wall_colour(front, v) != WOOD, "no plate in the baffle"
    for side in ("back", "side"):
        assert front_wall_colour(pr_design(side), v) == WOOD, side


def test_the_hole_behind_the_cut_is_drawn_where_the_radiator_stands():
    """The plate in the back wall and the hole in a side wall are not met by the cut; they are
    drawn dashed, against the back wall and at the depth of the place it was cut in."""
    for side in sb.PR_SIDES:
        d = pr_design(side)
        cab = sb.cabinet(d)
        t = float(cab["thickness"])
        _bw, D, H = (float(x) for x in cab["inner"])
        lay = sb._baffle_layout(cab, _bw, H)
        got = sb.radiator_places(d, cab["inner"], t, lay)
        hints = sk._hidden_holes(got, D, H, t)
        seat = 0.5 * float(sb.radiator_shape(d)["seat"])
        if side == "front":
            assert hints == []                          # the cut meets this one, drawn whole
            continue
        assert len(hints) == 1
        u0, v0, u1, v1 = hints[0]
        assert v1 - v0 == pytest.approx(2.0 * seat, abs=1.0)
        assert v0 > 0.0 and v1 < H                      # the band lies in the wall
        if side == "back":
            assert (u0, u1) == pytest.approx((D, D + t))
        else:                                           # in the wall, seen through the box
            assert -t <= u0 < u1 <= D + t
            assert u1 - u0 == pytest.approx(2.0 * seat, abs=1.0)


def test_a_passive_box_without_a_radiator_of_its_own_still_shows_a_plate(monkeypatch):
    """The picture of the type has to read as a box with a plate in the front, also when the
    user has not picked a unit yet: the physics is there, only the saw knows nothing."""
    light(monkeypatch)
    d = sk.default_design("passive")
    assert front_wall_colour(d, 0.25 * float(sb.cabinet(d)["inner"][2])) != WOOD
