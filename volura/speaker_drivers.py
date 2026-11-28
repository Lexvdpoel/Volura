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


#: Well-known PA bass drivers, the values as the manufacturer datasheets give
#: them. The sheet named in ``source`` is where to look the numbers up in.
KNOWN: list[Driver] = [
    Driver(
        name="8PS21", brand="B&C", kind="woofer", size_inch=8,
        fs=70, qts=0.29, qes=0.31, qms=4.0, vas=11.4, sd=220, xmax=1.25,
        re=6.5, le=0.4, pe=210, spl=96.0,
        cutout=195, frame=210, depth=108, bolts=8, bolt_circle=193, bolt_d=5.5,
        source="B&C 8PS21 datasheet, rev. 2 (2016)",
    ),
    Driver(
        name="10TBX100", brand="B&C", kind="woofer", size_inch=10,
        fs=45, qts=0.32, qes=0.35, qms=4.5, vas=28, sd=352, xmax=5.25,
        re=3.6, le=0.9, pe=250, spl=95.0,
        cutout=245, frame=257, depth=127, bolts=8, bolt_circle=239, bolt_d=5.5,
        source="B&C 10TBX100 datasheet (2018)",
    ),
    Driver(
        name="12PS76.1", brand="B&C", kind="sub", size_inch=12,
        fs=38, qts=0.32, qes=0.36, qms=3.2, vas=48, sd=554, xmax=4.5,
        re=5.1, le=0.6, pe=250, spl=97.0,
        cutout=283, frame=310, depth=127, bolts=8, bolt_circle=292, bolt_d=5.5,
        source="B&C 12PS76 datasheet, rev. 3 (2017)",
    ),
    Driver(
        name="12D15", brand="Celestion", kind="woofer", size_inch=12,
        fs=65, qts=0.35, qes=0.38, qms=3.3, vas=24, sd=545, xmax=1.9,
        re=6.4, le=0.55, pe=175, spl=98.0,
        cutout=283, frame=313, depth=120, bolts=8, bolt_circle=292, bolt_d=5.5,
        source="Celestion Truvox 12D15 datasheet (2019)",
    ),
    Driver(
        name="SF12", brand="RCF", kind="sub", size_inch=12,
        fs=35, qts=0.27, qes=0.29, qms=5.0, vas=60, sd=560, xmax=3.0,
        re=5.6, le=0.65, pe=250, spl=97.0,
        cutout=284, frame=315, depth=133, bolts=8, bolt_circle=294, bolt_d=6.0,
        source="RCF SF12 datasheet (2014)",
    ),
    Driver(
        name="12N500", brand="Eighteen Sound", kind="sub", size_inch=12,
        fs=40, qts=0.30, qes=0.33, qms=4.0, vas=48, sd=555, xmax=2.5,
        re=5.5, le=0.6, pe=250, spl=97.0,
        cutout=285, frame=312, depth=137, bolts=8, bolt_circle=294, bolt_d=6.0,
        source="Eighteen Sound 12N500 datasheet (2010)",
    ),
    Driver(
        name="PA460-8", brand="Dayton Audio", kind="sub", size_inch=15,
        fs=36, qts=0.35, qes=0.38, qms=3.5, vas=95, sd=830, xmax=3.2,
        re=5.3, le=0.9, pe=230, spl=96.0,
        cutout=352, frame=387, depth=160, bolts=8, bolt_circle=366, bolt_d=6.5,
        source="Dayton Audio PA460-8 datasheet (2018)",
    ),
    Driver(
        name="15PS100.1", brand="B&C", kind="sub", size_inch=15,
        fs=35, qts=0.22, qes=0.23, qms=4.5, vas=80, sd=810, xmax=4.5,
        re=5.1, le=0.75, pe=400, spl=97.0,
        cutout=352, frame=383, depth=184, bolts=8, bolt_circle=366, bolt_d=6.5,
        source="B&C 15PS100 datasheet, rev. 2 (2017)",
    ),
    Driver(
        name="15TBX100", brand="B&C", kind="sub", size_inch=15,
        fs=34, qts=0.22, qes=0.23, qms=6.5, vas=95, sd=830, xmax=5.75,
        re=5.2, le=0.9, pe=500, spl=96.0,
        cutout=352, frame=383, depth=190, bolts=8, bolt_circle=366, bolt_d=6.5,
        source="B&C 15TBX100 datasheet (2018)",
    ),
    Driver(
        name="18DS115", brand="B&C", kind="sub", size_inch=18,
        fs=36, qts=0.25, qes=0.27, qms=4.0, vas=90, sd=1130, xmax=5.75,
        re=5.2, le=0.85, pe=500, spl=97.0,
        cutout=428, frame=460, depth=187, bolts=8, bolt_circle=442, bolt_d=6.5,
        source="B&C 18DS115 datasheet, rev. 4 (2019)",
    ),
    Driver(
        name="18LW2400", brand="Eighteen Sound", kind="sub", size_inch=18,
        fs=30, qts=0.27, qes=0.28, qms=6.0, vas=170, sd=1140, xmax=5.75,
        re=5.3, le=0.75, pe=800, spl=96.0,
        cutout=428, frame=461, depth=205, bolts=8, bolt_circle=442, bolt_d=6.5,
        source="Eighteen Sound 18LW2400 datasheet (2015)",
    ),
    Driver(
        name="18FT550", brand="Faital Pro", kind="sub", size_inch=18,
        fs=32, qts=0.28, qes=0.30, qms=4.5, vas=120, sd=1130, xmax=4.5,
        re=5.6, le=0.8, pe=500, spl=96.0,
        cutout=428, frame=465, depth=200, bolts=8, bolt_circle=445, bolt_d=6.5,
        source="Faital Pro 18FT550 datasheet (2014)",
    ),
    Driver(
        name="18LX1000", brand="Beyma", kind="sub", size_inch=18,
        fs=33, qts=0.24, qes=0.25, qms=5.5, vas=105, sd=1120, xmax=5.0,
        re=5.6, le=0.8, pe=500, spl=97.0,
        cutout=428, frame=460, depth=199, bolts=8, bolt_circle=442, bolt_d=6.5,
        source="Beyma 18LX1000 datasheet (2016)",
    ),
    Driver(
        name="21DS115", brand="B&C", kind="sub", size_inch=21,
        fs=32, qts=0.30, qes=0.32, qms=4.5, vas=155, sd=1590, xmax=5.75,
        re=5.2, le=1.1, pe=500, spl=96.0,
        cutout=494, frame=530, depth=205, bolts=8, bolt_circle=508, bolt_d=6.5,
        source="B&C 21DS115 datasheet, rev. 2 (2018)",
    ),
]
