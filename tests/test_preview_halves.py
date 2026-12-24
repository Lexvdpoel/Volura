"""The previews that draw an assembled view on the left and the flat parts on the right keep
each drawing in its own half.

Review of the dice tower: the side view measured its points from the lowest corner of the
drawing and took that corner off the origin a second time, so a tower with its tray in
front (at negative y) slid right by the depth of the tray and lay over the flat parts. The
wine rack and the spice rack previews carried the same two lines.
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import sheet_dialogs  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    w = app_module.MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()
    yield w
    w.doc.dirty = False
    w.close()


def _ink(widget):
    img = widget.grab().toImage().convertToFormat(widget.grab().toImage().Format.Format_RGB32)
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    ys, xs = np.nonzero(a[:, :, :3].min(axis=2) < 190)
    return xs, ys


@pytest.mark.parametrize("dialog, assembled", [("DiceTowerDialog", "_side"),
                                               ("SpiceRackDialog", "_side"),
                                               ("WineRackDialog", "_front")])
def test_the_assembled_view_stays_in_the_left_half(win, monkeypatch, dialog, assembled):
    cls = getattr(sheet_dialogs, dialog)
    dlg = cls(win)
    preview = dlg.preview
    monkeypatch.setattr(type(preview), "_flat", lambda self, p, box: None)
    dlg.resize(1100, 900)
    dlg.show()
    QCoreApplication.processEvents()
    xs, ys = _ink(preview)
    assert len(xs) > 200, f"{dialog}: the assembled view drew nothing"
    box_w = preview.width() - 2 * preview.MARGIN
    left_right = preview.MARGIN + 0.5 * (box_w - preview.GAP)
    assert xs.max() <= left_right + 3, \
        f"{dialog}: {assembled} ran into the half of the flat parts"
    assert ys.min() >= preview.MARGIN - 3 and ys.max() <= preview.height() - preview.MARGIN + 3
    dlg.close()
