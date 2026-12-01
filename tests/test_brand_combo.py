"""The driver list opens as a menu with a submenu per brand; choosing in it sets the combobox."""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from volura import speaker_dialogs as sd  # noqa: E402
from volura.brand_combo import BRAND_ROLE, OWN_ROLE, SIZE_ROLE, BrandCombo  # noqa: E402
from volura.speaker_drivers import Driver, known_drivers  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])


def _combo():
    combo = BrandCombo()
    for name, brand, size, own in (("15TBX100", "B&C", 15, False), ("8PS21", "B&C", 8, False),
                                   ("18FH500", "Faital Pro", 18, False), ("Mine", "", 12, True)):
        combo.addItem(f"{brand} {name}".strip(), name)
        row = combo.count() - 1
        combo.setItemData(row, brand, BRAND_ROLE)
        combo.setItemData(row, size, SIZE_ROLE)
        combo.setItemData(row, own, OWN_ROLE)
    return combo


def _submenus(menu):
    return {a.menu().objectName(): a.menu() for a in menu.actions() if a.menu()}


def test_one_submenu_per_brand_sorted_by_size_and_own_drivers_apart():
    combo = _combo()
    subs = _submenus(combo.build_menu())
    assert set(subs) == {"brand:B&C", "brand:Faital Pro", "brand:own"}
    bc = [a.text() for a in subs["brand:B&C"].actions() if not a.isSeparator()]
    assert bc == ["8PS21", "15TBX100"]                 # by size, without the brand again
    assert subs["brand:B&C"].title().startswith("B&&C")  # shown as B&C, not as B_C
    assert [a.text() for a in subs["brand:own"].actions()] == ["Mine"]


def test_choosing_in_a_submenu_sets_the_combobox_and_marks_it():
    combo = _combo()
    seen = []
    combo.currentIndexChanged.connect(seen.append)
    act = next(a for a in _submenus(combo.build_menu())["brand:Faital Pro"].actions())
    act.trigger()
    assert combo.currentData() == "18FH500" and seen
    again = next(a for a in _submenus(combo.build_menu())["brand:Faital Pro"].actions())
    assert again.font().bold() and not again.icon().isNull()


def test_the_speaker_dialog_lists_every_known_driver_under_its_brand(own_driver):
    dlg = sd.SpeakerCabinetDialog(None)
    try:
        dlg._leave = lambda: None
        subs = _submenus(dlg.driver.build_menu())
        listed = sum(len([a for a in m.actions() if not a.isSeparator()]) for m in subs.values())
        assert listed == len(known_drivers()) + len(sd.user_drivers())
        for d in known_drivers():
            assert f"brand:{d.brand}" in subs, d.brand
    finally:
        dlg.reject()
        dlg.deleteLater()


@pytest.fixture
def own_driver(monkeypatch):
    monkeypatch.setattr(sd, "user_drivers", lambda: [Driver(name="Mine", fs=30, qts=0.3, vas=100,
                                                              sd=800, re=5, size_inch=15)])
