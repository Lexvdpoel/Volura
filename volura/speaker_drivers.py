"""Thiele-Small data of the bass drivers Volura knows.

Qt-free on purpose: the acoustics in ``speaker_box`` and the dialog in
``speaker_dialogs`` both use this module, and the tests have to be able to
import it without a QApplication.

The data are the values of the manufacturer datasheets, transcribed by hand;
``source`` says which sheet. The parameters of a driver are only useful
together, so ``validate`` checks the obvious consistency (Qts against Qes and
Qms) and returns warnings for what looks off without refusing the driver: a
datasheet that gives Qts only is still perfectly usable.

User drivers (the ones the user adds in the dialog) live as JSON in the
setting ``speaker_drivers``; ``drivers_to_json`` and ``drivers_from_json``
convert, and are tolerant: a broken entry is skipped, never fatal.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace

from volura.i18n import tr

#: setting that holds the user drivers as JSON
SETTING_DRIVERS = "speaker_drivers"


def compute_qts(qes: float, qms: float) -> float:
    """Total Q of the driver from the electrical and mechanical Q.

    Qts = Qes Qms / (Qes + Qms); 0 when the data are not there.
    """
    if qes <= 0 or qms <= 0:
        return 0.0
    return qes * qms / (qes + qms)


@dataclass
class Driver:
    """One loudspeaker driver with its Thiele-Small parameters.

    Units: Hz for the frequencies, litre for Vas and the displacement, cm2 for
    the radiating area, mm for the mechanical sizes, ohm / mH / W / dB for the
    rest. A displacement of 0 means: estimate it from the cutout and the
    mounting depth.
    """

    name: str = ""
    brand: str = ""
    kind: str = "sub"  # "sub" or "woofer"
    size_inch: float = 18.0
    fs: float = 0.0  # Hz, free-air resonance
    qts: float = 0.0
    qes: float = 0.0
    qms: float = 0.0
    vas: float = 0.0  # litre, equivalent compliance volume
    sd: float = 0.0  # cm2, effective radiating area
    xmax: float = 0.0  # mm, one way
    re: float = 0.0  # ohm, DC resistance
    le: float = 0.0  # mH, voice coil inductance
    pe: float = 0.0  # W RMS, the datasheet power used as test power
    spl: float = 0.0  # dB SPL 1 W / 1 m of the datasheet
    cutout: float = 0.0  # mm, mounting hole in the baffle
    frame: float = 0.0  # mm, outer diameter of the frame
    depth: float = 0.0  # mm, mounting depth behind the baffle
    bolts: int = 8
    bolt_circle: float = 0.0  # mm, diameter of the bolt circle
    bolt_d: float = 6.0  # mm, diameter of one bolt hole
    displacement: float = 0.0  # litre, 0 = estimate
    source: str = ""  # datasheet title and year

    # --------------------------------------------------------------- helpers

    @property
    def qts_check(self) -> float:
        """Qts as it follows from Qes and Qms (0 when they are missing)."""
        return compute_qts(self.qes, self.qms)

    @property
    def volume_displaced(self) -> float:
        """Volume the magnet and basket take from the box, in litres."""
        if self.displacement > 0:
            return self.displacement
        if self.cutout <= 0 or self.depth <= 0:
            return 0.0
        area = math.pi / 4.0 * (self.cutout / 1000.0) ** 2  # m2
        return 0.4 * area * (self.depth / 1000.0) * 1000.0

    @property
    def label(self) -> str:
        """One line for the comboboxes of the dialog."""
        brand = f"{self.brand} " if self.brand else ""
        return tr("{brand}{name} ({size}, {fs} Hz)").format(
            brand=brand, name=self.name, size=f'{self.size_inch:g}"',
            fs=f"{self.fs:g}",
        )

    def with_qts(self) -> "Driver":
        """Copy with Qts filled in from Qes and Qms when it was left 0."""
        if self.qts <= 0 and self.qts_check > 0:
            return replace(self, qts=round(self.qts_check, 4))
        return replace(self)

    # ----------------------------------------------------------- (de)serialise

    def to_dict(self) -> dict:
        """Plain dict for the setting; every value a str, int or float."""
        return {
            "name": self.name,
            "brand": self.brand,
            "kind": self.kind,
            "size_inch": self.size_inch,
            "fs": self.fs,
            "qts": self.qts,
            "qes": self.qes,
            "qms": self.qms,
            "vas": self.vas,
            "sd": self.sd,
            "xmax": self.xmax,
            "re": self.re,
            "le": self.le,
            "pe": self.pe,
            "spl": self.spl,
            "cutout": self.cutout,
            "frame": self.frame,
            "depth": self.depth,
            "bolts": self.bolts,
            "bolt_circle": self.bolt_circle,
            "bolt_d": self.bolt_d,
            "displacement": self.displacement,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Driver":
        """Driver from a dict as made by to_dict; a missing key keeps default.

        Oddities of hand-written JSON (a number stored as text, a comma as
        decimal separator) are accepted; a value that is no number at all
        becomes 0, so one bad field does not lose the whole driver.
        """
        fields = {}
        for key, default in cls().to_dict().items():
            if key not in data:
                continue
            value = data[key]
            if isinstance(default, str):
                fields[key] = "" if value is None else str(value)
            elif isinstance(default, int):
                fields[key] = int(_num(value, 0))
            else:
                fields[key] = _num(value, 0.0)
        driver = cls(**fields)
        if driver.kind not in ("sub", "woofer"):
            driver.kind = "sub"
        return driver


def _num(value, default: float) -> float:
    """Value of a JSON field as a float; the default when it is not a number."""
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).replace(",", ".").strip())
    except ValueError:
        return default


def drivers_to_json(drivers: list[Driver]) -> str:
    """The drivers as the JSON text of the setting."""
    return json.dumps([d.to_dict() for d in drivers], ensure_ascii=False)


def drivers_from_json(text: str) -> list[Driver]:
    """Drivers from the JSON text of the setting; unusable input gives []."""
    if not text:
        return []
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        return []
    if not isinstance(data, list):
        return []
    drivers = []
    for item in data:
        if isinstance(item, dict):
            driver = Driver.from_dict(item)
            if driver.name:
                drivers.append(driver)
    return drivers


def validate(driver: Driver) -> list[str]:
    """Warnings about the data of a driver; empty when everything is sane.

    Never an error: a datasheet that gives only Qts still designs a box, the
    user only sees what could not be checked.
    """
    warnings: list[str] = []
    if not driver.name.strip():
        warnings.append(tr("The driver has no name."))
    if driver.fs <= 0:
        warnings.append(tr("The driver has no resonance frequency Fs."))
    if driver.vas <= 0:
        warnings.append(tr("The driver has no equivalent volume Vas."))
    if driver.sd <= 0:
        warnings.append(tr("The driver has no radiating area Sd."))
    if driver.re <= 0:
        warnings.append(tr("The driver has no voice coil resistance Re."))
    if driver.xmax <= 0:
        warnings.append(tr("The driver has no excursion Xmax."))
    if driver.cutout <= 0:
        warnings.append(tr("The driver has no cutout diameter."))
    if driver.frame and driver.cutout and driver.frame < driver.cutout:
        warnings.append(tr("The frame is smaller than the cutout."))
    if driver.qes <= 0 or driver.qms <= 0:
        if driver.qts > 0:
            warnings.append(
                tr("Qes and Qms are missing, so Qts ({qts}) cannot be "
                   "checked.").format(qts=f"{driver.qts:.3f}")
            )
    else:
        check = driver.qts_check
        if driver.qts <= 0:
            warnings.append(
                tr("Qts was computed from Qes and Qms: {qts}.").format(
                    qts=f"{check:.3f}"
                )
            )
        elif check > 0 and abs(driver.qts - check) / check > 0.05:
            warnings.append(
                tr("Qts ({qts}) does not match Qes and Qms ({check}), over "
                   "5% apart.").format(
                    qts=f"{driver.qts:.3f}", check=f"{check:.3f}"
                )
            )
    return warnings


def known_drivers() -> list[Driver]:
    """A copy of the built-in drivers, in the order of the combobox."""
    return [replace(d) for d in KNOWN]


def find_driver(name: str, extra: list[Driver] | None = None) -> Driver | None:
    """The known (or extra) driver with this name; None when there is none."""
    for driver in list(KNOWN) + list(extra or []):
        if driver.name == name:
            return replace(driver)
    return None


#: Well-known PA bass drivers, the values as the manufacturer datasheets give them (checked
#: 28 Nov 2026 against the sheet named in ``source``). Power is the nominal / AES figure of
#: the sheet, sensitivity as the sheet states it (2.83 V or 1 W at 1 m). Where a sheet gives
#: no bolt hole, the clearance of the screw it names is used.
KNOWN: list[Driver] = [
    Driver(
        name="8PS21", brand="B&C", kind="woofer", size_inch=8,
        fs=73, qts=0.33, qes=0.36, qms=4.2, vas=14, sd=220, xmax=5.0,
        re=5.4, le=0.5, pe=200, spl=94.0,
        cutout=187, frame=225, depth=91, bolts=8, bolt_circle=210, bolt_d=6.5,
        source="B&C 8PS21 product page and drawing, bcspeakers.com",
    ),
    Driver(
        name="10PS26", brand="B&C", kind="woofer", size_inch=10,
        fs=54, qts=0.29, qes=0.33, qms=2.9, vas=38, sd=320, xmax=5.5,
        re=6.0, le=1.2, pe=350, spl=96.0,
        cutout=230, frame=262, depth=123, bolts=4, bolt_circle=245, bolt_d=7.0,
        source="B&C 10PS26 product page and drawing, bcspeakers.com",
    ),
    Driver(
        name="TF1225", brand="Celestion", kind="woofer", size_inch=12,
        fs=55.6, qts=0.37, qes=0.42, qms=3.112, vas=67.27, sd=530.93, xmax=4.5,
        re=5.08, le=0.86, pe=250, spl=97.0,
        cutout=283, frame=309, depth=130, bolts=4, bolt_circle=297, bolt_d=7.9,
        source="Celestion TF1225 datasheet, celestion.com",
    ),
    Driver(
        name="12PS100", brand="B&C", kind="sub", size_inch=12,
        fs=44, qts=0.27, qes=0.29, qms=3.9, vas=47, sd=531, xmax=8.0,
        re=5.3, le=2.0, pe=700, spl=93.0,
        cutout=281, frame=319, depth=118, bolts=8, bolt_circle=299, bolt_d=7.0,
        source="B&C 12PS100 product page and drawing, bcspeakers.com",
    ),
    Driver(
        name="12NLW9300", brand="Eighteen Sound", kind="sub", size_inch=12,
        fs=47, qts=0.42, qes=0.45, qms=5.5, vas=56, sd=531, xmax=8.0,
        re=4.7, le=0.53, pe=800, spl=97.0,
        cutout=282, frame=315, depth=153, bolts=8, bolt_circle=296, bolt_d=6.5,
        source="Eighteen Sound 12NLW9300 datasheet, eighteensound.it",
    ),
    Driver(
        name="LF12G301", brand="RCF", kind="sub", size_inch=12,
        fs=43, qts=0.22, qes=0.23, qms=4.6, vas=97, sd=531, xmax=7.0,
        re=5.8, le=1.2, pe=450, spl=97.0,
        cutout=282, frame=320, depth=140, bolts=8, bolt_circle=298, bolt_d=7.0,
        source="RCF LF12G301 specsheet (2025), rcf.it; Sd from the 260 mm piston diameter",
    ),
    Driver(
        name="15PS100", brand="B&C", kind="sub", size_inch=15,
        fs=39, qts=0.43, qes=0.47, qms=6.0, vas=103, sd=855, xmax=8.0,
        re=5.2, le=2.0, pe=700, spl=95.0,
        cutout=354, frame=393, depth=168, bolts=8, bolt_circle=374, bolt_d=7.0,
        source="B&C 15PS100 product page and drawing, bcspeakers.com",
    ),
    Driver(
        name="15TBX100", brand="B&C", kind="sub", size_inch=15,
        fs=35, qts=0.28, qes=0.30, qms=5.2, vas=113, sd=855, xmax=9.0,
        re=5.1, le=1.6, pe=1000, spl=96.0,
        cutout=354, frame=393, depth=181, bolts=8, bolt_circle=374, bolt_d=7.0,
        source="B&C 15TBX100 product page and drawing, bcspeakers.com",
    ),
    Driver(
        name="18DS115", brand="B&C", kind="sub", size_inch=18,
        fs=30, qts=0.20, qes=0.21, qms=4.3, vas=168, sd=1210, xmax=16.5,
        re=5.0, le=3.85, pe=1700, spl=98.0,
        cutout=425, frame=460, depth=248, bolts=8, bolt_circle=442, bolt_d=6.5,
        source="B&C 18DS115 product page and drawing, bcspeakers.com",
    ),
    Driver(
        name="18LW2400", brand="Eighteen Sound", kind="sub", size_inch=18,
        fs=35, qts=0.31, qes=0.32, qms=7.2, vas=230, sd=1225, xmax=9.5,
        re=5.0, le=1.35, pe=1200, spl=98.0,
        cutout=416, frame=462, depth=214, bolts=8, bolt_circle=438, bolt_d=8.5,
        source="Eighteen Sound 18LW2400 datasheet (8 ohm), eighteensound.it",
    ),
    Driver(
        name="18FH500", brand="Faital Pro", kind="sub", size_inch=18,
        fs=30, qts=0.35, qes=0.36, qms=12.5, vas=417.9, sd=1207, xmax=9.25,
        re=5.1, le=1.35, pe=600, spl=99.0,
        cutout=424, frame=460, depth=202, bolts=8, bolt_circle=440, bolt_d=7.4,
        source="Faital Pro 18FH500 datasheet, faitalpro.com",
    ),
    Driver(
        name="18LX60V2", brand="Beyma", kind="sub", size_inch=18,
        fs=35, qts=0.48, qes=0.50, qms=15.7, vas=236, sd=1320, xmax=8.0,
        re=5.1, le=2.1, pe=700, spl=98.0,
        cutout=415, frame=462, depth=198, bolts=8, bolt_circle=438, bolt_d=7.0,
        source="Beyma 18LX60V2 datasheet, beyma.com",
    ),
    Driver(
        name="PA460-8", brand="Dayton Audio", kind="sub", size_inch=18,
        fs=28.3, qts=0.33, qes=0.34, qms=11.2, vas=402, sd=1241.1, xmax=6.0,
        re=5.6, le=3.9, pe=500, spl=97.8,
        cutout=425, frame=460, depth=198, bolts=8, bolt_circle=445, bolt_d=8.6,
        source="Dayton Audio PA460-8 specification sheet, daytonaudio.com",
    ),
    Driver(
        name="21DS115", brand="B&C", kind="sub", size_inch=21,
        fs=34, qts=0.27, qes=0.28, qms=10.2, vas=204, sd=1620, xmax=16.5,
        re=5.1, le=4.9, pe=1700, spl=99.0,
        cutout=508, frame=547, depth=255, bolts=8, bolt_circle=527, bolt_d=8.0,
        source="B&C 21DS115 product page and drawing, bcspeakers.com",
    ),
]
