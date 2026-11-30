"""The sketches of the speaker cabinet types beside and under the cabinet type of the dialog.

Every kind the dialog offers has its own picture, drawn and not blank, different from the
others, in the light and in the dark theme; the combo box carries the small ones and the
large one follows what is chosen.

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

from volura import speaker_dialogs, speaker_sketch as sk, theme  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])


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
