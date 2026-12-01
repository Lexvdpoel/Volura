"""A combobox whose list opens as a menu with one submenu per brand.

The speaker dialog knows many drivers; one long list is hard to search. `BrandCombo` keeps the
whole QComboBox interface (items, data, the current index and its signals), so the dialog works
with it as with any combobox; only the popup differs: a menu with a submenu per brand, and in it
the drivers by size. Items whose `OWN_ROLE` is true (the ones the user added) come after a line,
in a submenu of their own.
"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QComboBox, QMenu

from .i18n import tr

#: item data: the brand of the item ("" = none)
BRAND_ROLE = Qt.UserRole + 2
#: item data: the size in inch, to sort a brand's submenu and head its groups
SIZE_ROLE = Qt.UserRole + 3
#: item data: true for an item the user added (the speaker dialog sets it)
OWN_ROLE = Qt.UserRole + 1


def _plain(text: str) -> str:
    """A menu text shown as it is: a single & would underline the next letter instead."""
    return text.replace("&", "&&")


class BrandCombo(QComboBox):
    """A QComboBox whose popup is a menu grouped by brand."""

    def build_menu(self) -> QMenu:
        """The popup menu, built from the items as they are now (also used by the tests)."""
        menu = QMenu(self)
        brands: dict[str, list[int]] = {}
        own: list[int] = []
        for row in range(self.count()):
            if self.itemData(row) is None and not self.itemText(row):
                continue                                        # a separator
            if self.itemData(row, OWN_ROLE):
                own.append(row)
            else:
                brands.setdefault(str(self.itemData(row, BRAND_ROLE) or ""), []).append(row)
        current = self.currentIndex()
        for brand in sorted(brands, key=lambda b: (b == "", b.casefold())):
            rows = brands[brand]
            sub = menu.addMenu(_plain(f"{brand or tr('Other')} ({len(rows)})"))
            sub.setObjectName(f"brand:{brand}")
            if current in rows:
                sub.setIcon(self._dot())
            last = None
            for row in sorted(rows, key=self._order):
                size = self.itemData(row, SIZE_ROLE)
                if size and size != last and len(rows) > 4:
                    sub.addSection(f'{float(size):g}"')
                last = size
                self._add(sub, row, current)
        if own:
            menu.addSeparator()
            sub = menu.addMenu(_plain(tr("My drivers") + f" ({len(own)})"))
            sub.setObjectName("brand:own")
            for row in own:
                self._add(sub, row, current)
        return menu

    def _order(self, row: int):
        size = self.itemData(row, SIZE_ROLE)
        return (float(size) if size else 0.0, self.itemText(row).casefold())

    def _add(self, menu: QMenu, row: int, current: int) -> QAction:
        text = self.itemText(row)
        brand = str(self.itemData(row, BRAND_ROLE) or "")
        if brand and text.startswith(brand + " "):
            text = text[len(brand) + 1:]                        # the submenu already says it
        act = menu.addAction(_plain(text))
        act.setData(row)
        if row == current:                                      # the one chosen now
            font = act.font()
            font.setBold(True)
            act.setFont(font)
            act.setIcon(self._dot())
        act.triggered.connect(lambda _checked=False, r=row: self.setCurrentIndex(r))
        return act

    def _dot(self):
        from PySide6.QtGui import QIcon, QPainter, QPixmap
        pix = QPixmap(10, 10)
        pix.fill(Qt.transparent)
        p = QPainter(pix)
        p.setRenderHint(QPainter.Antialiasing)
        p.setBrush(self.palette().highlight())
        p.setPen(Qt.NoPen)
        p.drawEllipse(2, 2, 6, 6)
        p.end()
        return QIcon(pix)

    def showPopup(self):
        menu = self.build_menu()
        menu.setMinimumWidth(self.width())
        menu.exec(self.mapToGlobal(self.rect().bottomLeft()))
        menu.deleteLater()
