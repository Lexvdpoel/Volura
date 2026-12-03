"""Thiele-Small data of the bass drivers Volura knows.

Qt-free on purpose: the acoustics in ``speaker_box`` and the dialog in
``speaker_dialogs`` both use this module, and the tests have to be able to
import it without a QApplication.

The data are the values of the manufacturer datasheets, transcribed by hand;
``source`` says which sheet. The parameters of a driver are only useful
together, so ``validate`` checks the obvious consistency (Qts against Qes and
Qms, and the Mms, Cms and Bl of the sheet against the ones that follow from Fs,
Vas, Sd, Re and Qes) and returns warnings for what looks off without refusing
the driver: a datasheet that gives Qts only is still perfectly usable.

User drivers (the ones the user adds in the dialog) live as JSON in the
setting ``speaker_drivers``; ``drivers_to_json`` and ``drivers_from_json``
convert, and are tolerant: a broken entry is skipped, never fatal.

The same happens one level down for the passive radiators of a box, which are
not drivers at all and so have a list, a setting ``speaker_radiators`` and a
dialog of their own.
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


#: how far a value of the datasheet may stand from the one that follows from the rest of the
#: data before ``validate`` says something about it
PARAMETER_SPAN = 0.10      # relative, for Mms, Cms and Bl
SENSITIVITY_SPAN = 3.0     # dB, for the sensitivity of the sheet
#: the cone of a driver of N inch covers between this and this fraction of N inch; the rest of
#: the name is the frame, the surround and the height of the roll
SD_SPAN = (0.6, 0.95)


def air() -> tuple[float, float]:
    """The density of air and the speed of sound, as ``speaker_box`` uses them too.

    The import stands inside the function because ``speaker_box`` imports this module; whoever
    asks for the constants of the air has the acoustics loaded anyway.
    """
    from .speaker_box import C_AIR, RHO
    return RHO, C_AIR


@dataclass(frozen=True)
class Derived:
    """What the data of a driver amount to (0 = the data for it are not there)."""

    cms: float = 0.0   # mm/N, compliance of the suspension
    mms: float = 0.0   # g, mass of the moving system
    bl: float = 0.0    # T m, force factor of the motor
    spl: float = 0.0   # dB SPL with 1 W at 1 m, in front of a baffle


def derived_parameters(driver: Driver) -> Derived:
    """The Cms, Mms, Bl and sensitivity that follow from Fs, Vas, Sd, Re and Qes.

    The equations of Small, turned around: Vas and Sd give the compliance of the suspension,
    that compliance with Fs gives the moving mass, and Qes says how hard the motor drives it.
    The sensitivity needs no data beyond these, so the figure of the sheet checks the whole
    set at once. A missing Qes is filled with Qts, which is close for these drivers.
    """
    rho, c_air = air()
    vas = driver.vas / 1000.0        # litre -> m3
    sd = driver.sd / 10000.0         # cm2 -> m2
    if driver.fs <= 0 or vas <= 0 or sd <= 0:
        return Derived()
    cms = vas / (rho * c_air ** 2 * sd ** 2)                # m/N
    mms = 1.0 / ((2.0 * math.pi * driver.fs) ** 2 * cms)    # kg
    out = Derived(cms=cms * 1000.0, mms=mms * 1000.0)
    qes = driver.qes if driver.qes > 0 else driver.qts
    if driver.re <= 0 or qes <= 0:
        return out
    bl = math.sqrt(2.0 * math.pi * driver.fs * mms * driver.re / qes)
    eta = rho * bl ** 2 * sd ** 2 / (2.0 * math.pi * c_air * driver.re * mms ** 2)
    return replace(out, bl=bl, spl=112.1 + 10.0 * math.log10(eta))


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
    kind: str = "sub"  # "sub", "woofer" or "midbass"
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
    mms: float = 0.0  # g, moving mass of the datasheet, 0 = the sheet does not give it
    cms: float = 0.0  # mm/N, compliance of the datasheet, 0 = the sheet does not give it
    bl: float = 0.0  # T m, force factor of the datasheet, 0 = the sheet does not give it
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
            "mms": self.mms,
            "cms": self.cms,
            "bl": self.bl,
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
        if driver.kind not in ("sub", "woofer", "midbass"):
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
    warnings += _parameter_checks(driver)
    return warnings


#: the fields of the datasheet that follow from the rest of the data, with the unit the datasheet
#: and the fields of the dialog use and the decimals they are shown with
CHECKED_FIELDS = (("Mms", "mms", " g", 1), ("Cms", "cms", " mm/N", 4), ("Bl", "bl", " T m", 2))


def _parameter_checks(driver: Driver) -> list[str]:
    """Warnings about the data of a driver that disagree with each other.

    Mms, Cms and Bl are on most sheets and all three follow from Fs, Vas, Sd, Re and Qes, so
    the two figures have to agree. The sensitivity of a sheet is the one place where a maker is
    free: some measure the maximum of the midband instead of the low end, and some drive the
    coil with 2.83 V instead of 1 W, which is about 2 dB high here. The size of the cone is the
    other way round: a radiating area that does not fit the name of the driver is a transcribed
    0 or a wrong unit, and it moves the whole design.
    """
    warnings: list[str] = []
    here = derived_parameters(driver)
    for field, key, unit, decimals in CHECKED_FIELDS:
        given, check = getattr(driver, key), getattr(here, key)
        if given > 0 and check > 0 and abs(given - check) / check > PARAMETER_SPAN:
            warnings.append(
                tr("{field} of the datasheet ({given} {unit}) is over 10% away from the "
                   "one of these parameters ({check} {unit}).").format(
                        field=field, given=f"{given:g}", unit=unit.strip(),
                        check=f"{check:.{decimals}f}")
            )
    if (driver.spl > 0 and here.spl > 0
            and abs(driver.spl - here.spl) > SENSITIVITY_SPAN):
        warnings.append(
            tr("The sensitivity of the datasheet ({spl} dB) is over 3 dB away from the one "
               "of these parameters ({check} dB); a sheet measured at 2.83 V instead of 1 W "
               "stands about 2 dB high here.").format(
                    spl=f"{driver.spl:.1f}", check=f"{here.spl:.1f}")
        )
    if driver.size_inch > 0 and driver.sd > 0:
        cone = math.sqrt(4.0 * driver.sd / math.pi) / 2.54     # cm -> inch
        if not SD_SPAN[0] <= cone / driver.size_inch <= SD_SPAN[1]:
            warnings.append(
                tr("The radiating area of {sd} cm2 is a cone of {cone} inch, which does not "
                   "fit a driver of {size} inch.").format(
                        sd=f"{driver.sd:g}", cone=f"{cone:.1f}",
                        size=f"{driver.size_inch:g}")
            )
    return warnings


def holes_note(driver: Driver) -> str:
    """The note for a driver without bolt holes, "" for one with them.

    Some makers (Eminence, JBL) do not publish how many screws hold the driver; Volura then
    cuts only the hole the driver sits in, and the builder marks the screw holes from the driver
    itself. The dialog shows this with the warnings, so the baffle is never drilled blind.
    """
    if int(driver.bolts) > 0:
        return ""
    return tr("The mounting holes of {name} are not on the baffle: its maker does not publish "
              "them, so only the cutout is cut. Set the driver in the cutout, mark its screw "
              "holes and drill them by hand.").format(name=driver.name or tr("this driver"))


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
    # ---- more drivers, 1 Dec 2026: what Thomann sells of these brands, and the current pro
    # ranges of the others; every value from the maker's sheet named in `source`. A hole given
    # only as a screw has that screw's clearance; Precision Devices' cutout is the shoulder
    # diameter of the chassis, Lavoce's the basket behind the flange, rounded up.
    Driver(
        name='8NDL51', brand='B&C', kind='woofer', size_inch=8,
        fs=66, qts=0.37, qes=0.41, qms=3.6, vas=14, sd=220, xmax=7,
        re=5.3, le=0.5, pe=200, spl=94,
        cutout=187, frame=225, depth=90, bolts=8, bolt_circle=210, bolt_d=6.5,
        source='B&C Speakers 8NDL51 datasheet, bcspeakers.com',
    ),
    Driver(
        name='10NDL64', brand='B&C', kind='woofer', size_inch=10,
        fs=56, qts=0.26, qes=0.29, qms=3.4, vas=31, sd=320, xmax=6,
        re=5.7, le=0.9, pe=250, spl=97,
        cutout=230, frame=261, depth=113, bolts=4, bolt_circle=245, bolt_d=7,
        source='B&C Speakers 10NDL64 datasheet, bcspeakers.com',
    ),
    Driver(
        name='12NDL76', brand='B&C', kind='woofer', size_inch=12,
        fs=50, qts=0.2, qes=0.21, qms=4.2, vas=73, sd=522, xmax=7,
        re=5.3, le=1, pe=400, spl=100,
        cutout=283, frame=315, depth=141, bolts=8, bolt_circle=298, bolt_d=7,
        source='B&C Speakers 12NDL76 datasheet, bcspeakers.com',
    ),
    Driver(
        name='12NW76', brand='B&C', kind='woofer', size_inch=12,
        fs=40, qts=0.16, qes=0.17, qms=3.7, vas=76, sd=522, xmax=8,
        re=5.3, le=1.25, pe=500, spl=98.5,
        cutout=283, frame=315, depth=147, bolts=8, bolt_circle=298, bolt_d=7,
        source='B&C Speakers 12NW76 datasheet, bcspeakers.com',
    ),
    Driver(
        name='15NDL76', brand='B&C', kind='woofer', size_inch=15,
        fs=37, qts=0.22, qes=0.24, qms=4.5, vas=195, sd=855, xmax=7,
        re=5.3, le=1.5, pe=500, spl=99.5,
        cutout=354, frame=393, depth=171, bolts=8, bolt_circle=374, bolt_d=7,
        source='B&C Speakers 15NDL76 datasheet, bcspeakers.com',
    ),
    Driver(
        name='15NW76', brand='B&C', kind='woofer', size_inch=15,
        fs=42, qts=0.22, qes=0.23, qms=4.3, vas=130, sd=855, xmax=8,
        re=5.3, le=1.25, pe=600, spl=100.5,
        cutout=354, frame=393, depth=177, bolts=8, bolt_circle=374, bolt_d=7,
        source='B&C Speakers 15NW76 datasheet, bcspeakers.com',
    ),
    Driver(
        name='15TBW100', brand='B&C', kind='sub', size_inch=15,
        fs=39, qts=0.31, qes=0.33, qms=4.4, vas=96, sd=855, xmax=12,
        re=5.3, le=2.2, pe=1500, spl=96,
        cutout=354, frame=393, depth=191, bolts=8, bolt_circle=374, bolt_d=6.5,
        source='B&C Speakers 15TBW100 datasheet, bcspeakers.com',
    ),
    Driver(
        name='18SW115', brand='B&C', kind='sub', size_inch=18,
        fs=32, qts=0.3, qes=0.32, qms=5.6, vas=187, sd=1210, xmax=14,
        re=5.3, le=1.9, pe=1700, spl=97,
        cutout=425, frame=460, depth=242, bolts=8, bolt_circle=443, bolt_d=6.5,
        source='B&C Speakers 18SW115 datasheet, bcspeakers.com',
    ),
    Driver(
        name='18TBW100', brand='B&C', kind='sub', size_inch=18,
        fs=35, qts=0.39, qes=0.41, qms=8, vas=175, sd=1210, xmax=12,
        re=5.3, le=2.45, pe=1500, spl=96,
        cutout=425, frame=460, depth=241, bolts=8, bolt_circle=442, bolt_d=6.5,
        source='B&C Speakers 18TBW100 datasheet, bcspeakers.com',
    ),
    Driver(
        name='18TBX100', brand='B&C', kind='sub', size_inch=18,
        fs=34, qts=0.35, qes=0.37, qms=7.2, vas=212, sd=1210, xmax=9,
        re=5.1, le=1.6, pe=1200, spl=97,
        cutout=422, frame=460, depth=209, bolts=8, bolt_circle=440, bolt_d=7,
        source='B&C Speakers 18TBX100 datasheet, bcspeakers.com',
    ),
    Driver(
        name='21SW152', brand='B&C', kind='sub', size_inch=21,
        fs=32, qts=0.36, qes=0.38, qms=6.4, vas=200, sd=1680, xmax=15,
        re=6, le=2.2, pe=2000, spl=96,
        cutout=508, frame=547, depth=261, bolts=8, bolt_circle=527, bolt_d=8,
        source='B&C Speakers 21SW152 datasheet, bcspeakers.com',
    ),
    Driver(
        name='8P300Fe/N', brand='Beyma', kind='woofer', size_inch=8,
        fs=53, qts=0.31, qes=0.32, qms=14.3, vas=24.8, sd=220, xmax=6,
        re=5.2, le=0.4, pe=300, spl=94,
        cutout=181, frame=212, depth=97, bolts=8, bolt_circle=198, bolt_d=5,
        source='Beyma 8P300Fe/N datasheet, beyma.com',
    ),
    Driver(
        name='10G40', brand='Beyma', kind='woofer', size_inch=10,
        fs=45, qts=0.3, qes=0.32, qms=7.1, vas=49, sd=380, xmax=7,
        re=6.2, le=0.6, pe=400, spl=95,
        cutout=228, frame=260.5, depth=118, bolts=8, bolt_circle=243.5, bolt_d=6.6,
        source='Beyma 10G40 datasheet, beyma.com',
    ),
    Driver(
        name='12G40', brand='Beyma', kind='woofer', size_inch=12,
        fs=44, qts=0.3, qes=0.3, qms=11.6, vas=81, sd=530, xmax=7,
        re=6, le=2.1, pe=500, spl=97,
        cutout=278, frame=312, depth=133, bolts=8, bolt_circle=294.5, bolt_d=6.5,
        source='Beyma 12G40 datasheet, beyma.com',
    ),
    Driver(
        name='12P80Nd V2', brand='Beyma', kind='woofer', size_inch=12,
        fs=47, qts=0.19, qes=0.2, qms=5.2, vas=65, sd=550, xmax=7.5,
        re=5, le=0.9, pe=700, spl=100,
        cutout=283, frame=312, depth=132, bolts=8, bolt_circle=298, bolt_d=7,
        source='Beyma 12P80Nd V2 datasheet, beyma.com',
    ),
    Driver(
        name='15LX60V2', brand='Beyma', kind='woofer', size_inch=15,
        fs=42, qts=0.44, qes=0.45, qms=21.2, vas=105, sd=910, xmax=8,
        re=5.1, le=2.1, pe=700, spl=98,
        cutout=349.5, frame=388, depth=142, bolts=8, bolt_circle=370, bolt_d=6.5,
        source='Beyma 15LX60V2 datasheet, beyma.com',
    ),
    Driver(
        name='15P80Fe/N', brand='Beyma', kind='woofer', size_inch=15,
        fs=32, qts=0.18, qes=0.19, qms=5.5, vas=305, sd=880, xmax=7.5,
        re=5.3, le=1.2, pe=800, spl=101,
        cutout=352, frame=388, depth=164, bolts=8, bolt_circle=370, bolt_d=6.8,
        source='Beyma 15P80Fe/N datasheet, beyma.com',
    ),
    Driver(
        name='18P1000Fe V2/S', brand='Beyma', kind='sub', size_inch=18,
        fs=33, qts=0.32, qes=0.33, qms=10.5, vas=230, sd=1250, xmax=8,
        re=5.2, le=1.75, pe=1200, spl=98,
        cutout=415, frame=461, depth=212, bolts=8, bolt_circle=438, bolt_d=7.5,
        source='Beyma 18P1000Fe V2/S datasheet, beyma.com',
    ),
    Driver(
        name='21LEX1600Nd', brand='Beyma', kind='sub', size_inch=21,
        fs=30, qts=0.29, qes=0.3, qms=8.6, vas=305, sd=1734, xmax=14,
        re=5.4, le=4.7, pe=1600, spl=98,
        cutout=492, frame=545, depth=268, bolts=8, bolt_circle=522.5, bolt_d=9,
        source='Beyma 21LEX1600Nd datasheet, beyma.com',
    ),
    Driver(
        name='TF0818', brand='Celestion', kind='woofer', size_inch=8,
        fs=100, qts=0.429, qes=0.493, qms=3.311, vas=9.44, sd=226.98, xmax=5,
        re=6.72, le=0.75, pe=100, spl=94,
        cutout=183, frame=208, depth=99, bolts=4, bolt_circle=197, bolt_d=5.5,
        source='Celestion TF0818 datasheet, celestion.com',
    ),
    Driver(
        name='TF1020', brand='Celestion', kind='woofer', size_inch=10,
        fs=69.4, qts=0.323, qes=0.372, qms=2.454, vas=28.75, sd=346.36, xmax=4,
        re=5.45, le=0.6, pe=150, spl=97,
        cutout=229, frame=256, depth=110, bolts=4, bolt_circle=245, bolt_d=6,
        source='Celestion TF1020 datasheet, celestion.com',
    ),
    Driver(
        name='FTR12-4080DL', brand='Celestion', kind='sub', size_inch=12,
        fs=28.9, qts=0.303, qes=0.345, qms=2.466, vas=68.6, sd=530.93, xmax=13.6,
        re=6.24, le=2.07, pe=700, spl=88,
        cutout=282, frame=313, depth=169, bolts=8, bolt_circle=296, bolt_d=7,
        source='Celestion FTR12-4080DL datasheet, celestion.com',
    ),
    Driver(
        name='FTR15-4080FD', brand='Celestion', kind='sub', size_inch=15,
        fs=35.4, qts=0.277, qes=0.298, qms=3.913, vas=164.3, sd=855.3, xmax=8.5,
        re=5.6, le=1.38, pe=1000, spl=97,
        cutout=351, frame=385, depth=170, bolts=8, bolt_circle=370, bolt_d=7,
        source='Celestion FTR15-4080FD datasheet, celestion.com',
    ),
    Driver(
        name='TF1530', brand='Celestion', kind='woofer', size_inch=15,
        fs=42, qts=0.281, qes=0.313, qms=2.728, vas=162.2, sd=855.3, xmax=4,
        re=5.82, le=0.96, pe=400, spl=99,
        cutout=352, frame=385, depth=163, bolts=8, bolt_circle=369, bolt_d=6.2,
        source='Celestion TF1530 datasheet, celestion.com',
    ),
    Driver(
        name='CF1840JD', brand='Celestion', kind='sub', size_inch=18,
        fs=37, qts=0.397, qes=0.437, qms=4.372, vas=155, sd=1134.12, xmax=12.5,
        re=5.29, le=1.16, pe=1200, spl=97,
        cutout=414, frame=460, depth=220, bolts=8, bolt_circle=436.5, bolt_d=7,
        source='Celestion CF1840JD datasheet, celestion.com',
    ),
    Driver(
        name='FTR18-4080FD', brand='Celestion', kind='sub', size_inch=18,
        fs=25.2, qts=0.286, qes=0.304, qms=4.75, vas=408.72, sd=1134.12, xmax=8.5,
        re=5.62, le=1.5, pe=1000, spl=97,
        cutout=416, frame=452, depth=205, bolts=8, bolt_circle=434.5, bolt_d=7,
        source='Celestion FTR18-4080FD datasheet, celestion.com',
    ),
    Driver(
        name='TSQ2145', brand='Celestion', kind='sub', size_inch=21,
        fs=30, qts=0.344, qes=0.359, qms=8.393, vas=253.8, sd=1661.9, xmax=15,
        re=5, le=3.91, pe=1800, spl=97,
        cutout=505, frame=547, depth=255, bolts=8, bolt_circle=526.5, bolt_d=8.5,
        source='Celestion TSQ2145 datasheet, celestion.com',
    ),
    Driver(
        name='PWA8.50', brand='Ciare', kind='woofer', size_inch=8,
        fs=74, qts=0.38, qes=0.41, qms=5.5, vas=12, sd=227, xmax=6.8,
        re=5, le=0.82, pe=250, spl=95,
        cutout=186, frame=200, depth=96, bolts=8, bolt_circle=199, bolt_d=5.5,
        source='Ciare PWA8.50 datasheet, ciare.com',
    ),
    Driver(
        name='PWA10.64', brand='Ciare', kind='woofer', size_inch=10,
        fs=73, qts=0.38, qes=0.4, qms=8.45, vas=23, sd=346.4, xmax=4.5,
        re=5.2, le=0.85, pe=300, spl=97.5,
        cutout=233, frame=257, depth=109, bolts=8, bolt_circle=245, bolt_d=5.5,
        source='Ciare PWA10.64 datasheet, ciare.com',
    ),
    Driver(
        name='12.75W1', brand='Ciare', kind='woofer', size_inch=12,
        fs=49, qts=0.33, qes=0.34, qms=15, vas=67, sd=543, xmax=6,
        re=5.9, le=1.6, pe=350, spl=97,
        cutout=282, frame=315, depth=146, bolts=8, bolt_circle=295, bolt_d=7,
        source='Ciare 12.75W1 datasheet, ciare.com',
    ),
    Driver(
        name='15.00SW', brand='Ciare', kind='sub', size_inch=15,
        fs=29, qts=0.41, qes=0.44, qms=5.6, vas=111, sd=780, xmax=14,
        re=6.75, le=2.4, pe=1000, spl=91,
        cutout=354, frame=388, depth=178, bolts=8, bolt_circle=370, bolt_d=7,
        source='Ciare 15.00SW datasheet, ciare.com',
    ),
    Driver(
        name='18.00SW', brand='Ciare', kind='sub', size_inch=18,
        fs=36, qts=0.5, qes=0.55, qms=6.7, vas=93, sd=1134, xmax=14,
        re=7, le=3, pe=1000, spl=91.5,
        cutout=416, frame=460, depth=210, bolts=8, bolt_circle=440, bolt_d=7,
        source='Ciare 18.00SW datasheet, ciare.com',
    ),
    Driver(
        name='MB820-8', brand='Dayton Audio', kind='woofer', size_inch=8,
        fs=69, qts=0.46, qes=0.52, qms=3.83, vas=15.77, sd=211.24, xmax=4,
        re=5.26, le=1.04, pe=200, spl=94,
        cutout=181, frame=209, depth=100, bolts=8, bolt_circle=197, bolt_d=5,
        source='Dayton Audio MB820-8 datasheet, daytonaudio.com',
    ),
    Driver(
        name='PA255-8', brand='Dayton Audio', kind='woofer', size_inch=10,
        fs=50.5, qts=0.61, qes=0.66, qms=8.49, vas=41.2, sd=346.4, xmax=5,
        re=5.5, le=1.49, pe=300, spl=92.6,
        cutout=232, frame=254, depth=125, bolts=8, bolt_circle=245, bolt_d=5.5,
        source='Dayton Audio PA255-8 datasheet, daytonaudio.com',
    ),
    Driver(
        name='PA310-8', brand='Dayton Audio', kind='woofer', size_inch=12,
        fs=39, qts=0.29, qes=0.3, qms=8.85, vas=91.8, sd=530.9, xmax=5,
        re=5.5, le=1.68, pe=450, spl=96.1,
        cutout=283, frame=310, depth=143, bolts=8, bolt_circle=294, bolt_d=6.5,
        source='Dayton Audio PA310-8 datasheet, daytonaudio.com',
    ),
    Driver(
        name='8NMB420', brand='Eighteen Sound', kind='woofer', size_inch=8,
        fs=61, qts=0.28, qes=0.31, qms=4, vas=33, sd=230, xmax=5.8,
        re=5, le=0.35, pe=280, spl=95,
        cutout=186, frame=210, depth=99, bolts=6, bolt_circle=195, bolt_d=6.5,
        source='Eighteen Sound 8NMB420 datasheet, eighteensound.it',
    ),
    Driver(
        name='10NMB420', brand='Eighteen Sound', kind='woofer', size_inch=10,
        fs=56, qts=0.25, qes=0.26, qms=5, vas=40, sd=346, xmax=4,
        re=5, le=0.37, pe=350, spl=99,
        cutout=232, frame=260, depth=122, bolts=8, bolt_circle=244, bolt_d=6.5,
        source='Eighteen Sound 10NMB420 datasheet, eighteensound.it',
    ),
    Driver(
        name='12ND710', brand='Eighteen Sound', kind='woofer', size_inch=12,
        fs=52, qts=0.2, qes=0.2, qms=6, vas=92, sd=530, xmax=5,
        re=5, le=1, pe=450, spl=101,
        cutout=282, frame=315, depth=141, bolts=8, bolt_circle=296, bolt_d=7.15,
        source='Eighteen Sound 12ND710 datasheet, eighteensound.it (holes count/diameter from Eighteen Sound 12ND710 8 ohm PDF datasheet as hosted at toutlehautparleur.com)',
    ),
    Driver(
        name='15ND930', brand='Eighteen Sound', kind='woofer', size_inch=15,
        fs=36, qts=0.22, qes=0.23, qms=5.3, vas=206, sd=850, xmax=7.5,
        re=5.5, le=1.61, pe=500, spl=98,
        cutout=353, frame=387, depth=177, bolts=8, bolt_circle=370, bolt_d=6.5,
        source='Eighteen Sound 15ND930 datasheet, eighteensound.it',
    ),
    Driver(
        name='15NLW9500', brand='Eighteen Sound', kind='sub', size_inch=15,
        fs=35, qts=0.32, qes=0.34, qms=6.7, vas=163, sd=850, xmax=9,
        re=4.9, le=0.8, pe=1000, spl=96,
        cutout=353, frame=387, depth=177, bolts=8, bolt_circle=370, bolt_d=6.5,
        source='Eighteen Sound 15NLW9500 datasheet, eighteensound.it',
    ),
    Driver(
        name='15W700', brand='Eighteen Sound', kind='woofer', size_inch=15,
        fs=38, qts=0.3, qes=0.33, qms=3.8, vas=217, sd=850, xmax=6.5,
        re=5.7, le=1.57, pe=450, spl=99,
        cutout=353, frame=387, depth=168, bolts=8, bolt_circle=370, bolt_d=6.5,
        source='Eighteen Sound 15W700 datasheet, eighteensound.it',
    ),
    Driver(
        name='18LW1400', brand='Eighteen Sound', kind='sub', size_inch=18,
        fs=31, qts=0.29, qes=0.31, qms=7.2, vas=297, sd=1225, xmax=9,
        re=5, le=2.3, pe=1000, spl=98,
        cutout=416, frame=462, depth=215, bolts=8, bolt_circle=438, bolt_d=8.5,
        source='Eighteen Sound 18LW1400 datasheet, eighteensound.it',
    ),
    Driver(
        name='18NLW9601', brand='Eighteen Sound', kind='sub', size_inch=18,
        fs=39, qts=0.28, qes=0.3, qms=5.7, vas=120, sd=1130, xmax=14,
        re=4.7, le=2.19, pe=1800, spl=96,
        cutout=416, frame=462, depth=236, bolts=8, bolt_circle=440, bolt_d=8.5,
        source='Eighteen Sound 18NLW9601 datasheet, eighteensound.it',
    ),
    Driver(
        name='21LW1400', brand='Eighteen Sound', kind='sub', size_inch=21,
        fs=28, qts=0.24, qes=0.24, qms=9.32, vas=385, sd=1660, xmax=9.5,
        re=5, le=2.85, pe=1000, spl=99,
        cutout=492, frame=545, depth=259, bolts=8, bolt_circle=520, bolt_d=8.5,
        source='Eighteen Sound 21LW1400 datasheet, eighteensound.it',
    ),
    Driver(
        name='DL15X', brand='Electro-Voice', kind='woofer', size_inch=15,
        fs=42, qts=0.28, qes=0.3, qms=4.55, vas=195, sd=860, xmax=4.1,
        re=6, le=1.6, pe=400, spl=101,
        cutout=353, frame=384, depth=165, bolts=8, bolt_circle=371, bolt_d=7.1,
        source='Electro-Voice DL15X datasheet (EV document, copy hosted by Thomann)',
    ),
    Driver(
        name='EVX-180B', brand='Electro-Voice', kind='sub', size_inch=18,
        fs=29, qts=0.27, qes=0.29, qms=4, vas=416, sd=1220, xmax=6.4,
        re=5, le=1.6, pe=600, spl=98,
        cutout=425.5, frame=462.3, depth=188.5, bolts=8, bolt_circle=441.5, bolt_d=7.1,
        source='Electro-Voice EVX-180B datasheet (Telex/EV 11/2006, archive.org copy); cutout from EV Woofer Data Summary',
    ),
    Driver(
        name='8PR200', brand='Faital Pro', kind='woofer', size_inch=8,
        fs=58, qts=0.37, qes=0.38, qms=9.4, vas=16.9, sd=209, xmax=8.15,
        re=5.1, le=0.55, pe=200, spl=95,
        cutout=183, frame=223.75, depth=116.7, bolts=8, bolt_circle=210, bolt_d=5.5,
        source='Faital Pro 8PR200 datasheet, faitalpro.com',
    ),
    Driver(
        name='10PR300', brand='Faital Pro', kind='woofer', size_inch=10,
        fs=60, qts=0.28, qes=0.29, qms=5.8, vas=42.2, sd=348, xmax=4.92,
        re=5.4, le=0.6, pe=300, spl=98,
        cutout=232, frame=261, depth=115.3, bolts=4, bolt_circle=246, bolt_d=6,
        source='Faital Pro 10PR300 datasheet, faitalpro.com',
    ),
    Driver(
        name='12PR300', brand='Faital Pro', kind='woofer', size_inch=12,
        fs=50, qts=0.36, qes=0.37, qms=9.9, vas=92.6, sd=533, xmax=4.92,
        re=5.4, le=0.42, pe=300, spl=99,
        cutout=283, frame=315.2, depth=140.6, bolts=8, bolt_circle=298.5, bolt_d=7.4,
        source='Faital Pro 12PR300 datasheet, faitalpro.com',
    ),
    Driver(
        name='15PR400', brand='Faital Pro', kind='woofer', size_inch=15,
        fs=35, qts=0.32, qes=0.34, qms=6, vas=248.9, sd=857, xmax=5.75,
        re=5.1, le=0.72, pe=400, spl=99,
        cutout=356, frame=393, depth=165, bolts=8, bolt_circle=374, bolt_d=7.4,
        source='Faital Pro 15PR400 datasheet, faitalpro.com',
    ),
    Driver(
        name='15XL1400', brand='Faital Pro', kind='sub', size_inch=15,
        fs=38, qts=0.33, qes=0.34, qms=10.4, vas=91.2, sd=841, xmax=12.92,
        re=5.4, le=1.6, pe=1400, spl=96,
        cutout=354, frame=393, depth=217, bolts=8, bolt_circle=374, bolt_d=7.4,
        source='Faital Pro 15XL1400 datasheet, faitalpro.com',
    ),
    Driver(
        name='18HP1030', brand='Faital Pro', kind='sub', size_inch=18,
        fs=35, qts=0.41, qes=0.43, qms=11.6, vas=185.5, sd=1212, xmax=12.45,
        re=5, le=1.48, pe=1200, spl=98,
        cutout=421, frame=460, depth=208.5, bolts=8, bolt_circle=440, bolt_d=7.4,
        source='Faital Pro 18HP1030 datasheet, faitalpro.com',
    ),
    Driver(
        name='18XL1600', brand='Faital Pro', kind='sub', size_inch=18,
        fs=32, qts=0.36, qes=0.37, qms=9.3, vas=211.4, sd=1212, xmax=12.92,
        re=5.4, le=1.45, pe=1600, spl=98,
        cutout=422, frame=460, depth=231, bolts=8, bolt_circle=440, bolt_d=7.4,
        source='Faital Pro 18XL1600 datasheet, faitalpro.com',
    ),
    Driver(
        name='21XL3000', brand='Faital Pro', kind='sub', size_inch=21,
        fs=30, qts=0.25, qes=0.25, qms=8.8, vas=284.6, sd=1744, xmax=17.67,
        re=5.9, le=1.25, pe=3000, spl=98,
        cutout=508, frame=547, depth=279.5, bolts=8, bolt_circle=527, bolt_d=8.6,
        source='Faital Pro 21XL3000 datasheet, faitalpro.com',
    ),
    Driver(
        name='Sovereign 8-225', brand='Fane', kind='woofer', size_inch=8,
        fs=62, qts=0.38, qes=0.42, qms=4.3, vas=22, sd=213, xmax=5.5,
        re=6.1, le=1.47, pe=225, spl=97,
        cutout=183.89, frame=207.77, depth=94.99, bolts=8, bolt_circle=197.8, bolt_d=5.5,
        source='Fane Sovereign 8-225 datasheet, fane-international.com',
    ),
    Driver(
        name='Sovereign Pro 10-300', brand='Fane', kind='woofer', size_inch=10,
        fs=58, qts=0.32, qes=0.34, qms=6.08, vas=41, sd=378, xmax=5.5,
        re=5.7, le=1.68, pe=300, spl=98,
        cutout=227.83, frame=283.4, depth=111, bolts=4, bolt_circle=270, bolt_d=5.5,
        source='Fane Sovereign Pro 10-300 datasheet, fane-international.com',
    ),
    Driver(
        name='Sovereign 12-500LF', brand='Fane', kind='woofer', size_inch=12,
        fs=50, qts=0.51, qes=0.53, qms=7.5, vas=66, sd=576.1, xmax=5.5,
        re=5.9, le=2.36, pe=500, spl=95,
        cutout=285.75, frame=304.8, depth=144.52, bolts=8, bolt_circle=298, bolt_d=7,
        source='Fane Sovereign 12-500LF datasheet, fane-international.com',
    ),
    Driver(
        name='Sovereign Pro 12-500', brand='Fane', kind='woofer', size_inch=12,
        fs=43, qts=0.314, qes=0.35, qms=3.04, vas=107, sd=565, xmax=6,
        re=5.6, le=1.6, pe=500, spl=97.5,
        cutout=282.7, frame=314, depth=145, bolts=8, bolt_circle=294, bolt_d=7,
        source='Fane Sovereign Pro 12-500 datasheet, fane-international.com',
    ),
    Driver(
        name='Sovereign 15-400LF', brand='Fane', kind='woofer', size_inch=15,
        fs=41, qts=0.57, qes=0.62, qms=7.6, vas=210, sd=855.3, xmax=4.6,
        re=5.8, le=2.08, pe=400, spl=97,
        cutout=351.79, frame=381, depth=167.89, bolts=8, bolt_circle=369.2, bolt_d=6.35,
        source='Fane Sovereign 15-400LF datasheet, fane-international.com',
    ),
    Driver(
        name='Sovereign Pro 15-600LF', brand='Fane', kind='woofer', size_inch=15,
        fs=40, qts=0.37, qes=0.38, qms=8.8, vas=188, sd=856, xmax=6.9,
        re=6.5, le=1.85, pe=600, spl=98,
        cutout=351.79, frame=406.4, depth=174, bolts=4, bolt_circle=393.7, bolt_d=7.1,
        source='Fane Sovereign Pro 15-600LF datasheet, fane-international.com',
    ),
    Driver(
        name='Colossus 18XB', brand='Fane', kind='sub', size_inch=18,
        fs=33, qts=0.337, qes=0.358, qms=5.77, vas=236, sd=1131, xmax=7.5,
        re=6.5, le=1.99, pe=1000, spl=99,
        cutout=419.86, frame=485, depth=205, bolts=8, bolt_circle=468, bolt_d=7,
        source='Fane Colossus 18XB datasheet, fane-international.com',
    ),
    Driver(
        name='Colossus Prime 18XS', brand='Fane', kind='sub', size_inch=18,
        fs=33, qts=0.385, qes=0.404, qms=8.2, vas=257, sd=1210, xmax=12,
        re=5.2, le=1.5, pe=1200, spl=100,
        cutout=419.86, frame=485, depth=216, bolts=8, bolt_circle=468, bolt_d=7,
        source='Fane Colossus Prime 18XS datasheet, fane-international.com',
    ),
    Driver(
        name='WAF082.00', brand='Lavoce', kind='woofer', size_inch=8,
        fs=78, qts=0.37, qes=0.41, qms=3.66, vas=11.92, sd=220, xmax=6.3,
        re=5.5, le=0.185, pe=200, spl=95,
        cutout=186, frame=214, depth=106.5, bolts=8, bolt_circle=200, bolt_d=6.5,
        source='Lavoce WAF082.00 datasheet, lavocespeakers.com',
    ),
    Driver(
        name='WAF102.50', brand='Lavoce', kind='woofer', size_inch=10,
        fs=74, qts=0.38, qes=0.42, qms=4.01, vas=23.66, sd=350, xmax=5.1,
        re=5.7, le=0.68, pe=250, spl=97,
        cutout=232, frame=261, depth=111.3, bolts=8, bolt_circle=246, bolt_d=6.5,
        source='Lavoce WAF102.50 datasheet, lavocespeakers.com',
    ),
    Driver(
        name='WAF123.00', brand='Lavoce', kind='woofer', size_inch=12,
        fs=50, qts=0.26, qes=0.28, qms=4.93, vas=65.04, sd=531, xmax=7,
        re=4.7, le=0.82, pe=500, spl=99,
        cutout=287, frame=315, depth=155.9, bolts=8, bolt_circle=299, bolt_d=7,
        source='Lavoce WAF123.00 datasheet, lavocespeakers.com',
    ),
    Driver(
        name='WSF122.50', brand='Lavoce', kind='woofer', size_inch=12,
        fs=49, qts=0.33, qes=0.35, qms=6.64, vas=70.23, sd=531, xmax=4.7,
        re=5.6, le=0.82, pe=250, spl=97.5,
        cutout=281, frame=313, depth=137.7, bolts=8, bolt_circle=298.5, bolt_d=6.8,
        source='Lavoce WSF122.50 datasheet, lavocespeakers.com',
    ),
    Driver(
        name='SSF153.00', brand='Lavoce', kind='sub', size_inch=15,
        fs=47, qts=0.41, qes=0.44, qms=5.19, vas=116.92, sd=855, xmax=6.7,
        re=5.1, le=1.06, pe=400, spl=98,
        cutout=354, frame=384.4, depth=167.1, bolts=8, bolt_circle=369.9, bolt_d=6.8,
        source='Lavoce SSF153.00 datasheet, lavocespeakers.com',
    ),
    Driver(
        name='WAF153.00', brand='Lavoce', kind='woofer', size_inch=15,
        fs=43, qts=0.37, qes=0.39, qms=9, vas=146.26, sd=855, xmax=7,
        re=4.7, le=0.91, pe=500, spl=99,
        cutout=354, frame=393, depth=174.4, bolts=8, bolt_circle=373, bolt_d=7,
        source='Lavoce WAF153.00 datasheet, lavocespeakers.com',
    ),
    Driver(
        name='SAF184.03', brand='Lavoce', kind='sub', size_inch=18,
        fs=38, qts=0.42, qes=0.44, qms=6.39, vas=143.23, sd=1220, xmax=12.1,
        re=5.7, le=1.98, pe=1500, spl=96,
        cutout=423, frame=460, depth=227.4, bolts=8, bolt_circle=442, bolt_d=7,
        source='Lavoce SAF184.03 datasheet, lavocespeakers.com',
    ),
    Driver(
        name='SP-15A/402PA', brand='Monacor', kind='sub', size_inch=15,
        fs=36, qts=0.31, qes=0.33, qms=7.45, vas=235, sd=881, xmax=5,
        re=6.5, le=0.9, pe=400, spl=100,
        cutout=350, frame=390, depth=158, bolts=8, bolt_circle=370, bolt_d=7,
        source='Monacor SP-15A/402PA datasheet + drawing G104940Z, monacor-webshop.com',
    ),
    Driver(
        name='10NT-65MB', brand='P.Audio', kind='woofer', size_inch=10,
        fs=70, qts=0.56, qes=0.62, qms=7.12, vas=18.5, sd=352.9, xmax=3.5,
        re=6.5, le=0.42, pe=300, spl=96,
        cutout=230, frame=262, depth=127.8, bolts=8, bolt_circle=265.2, bolt_d=6.5,
        source='P.Audio 10NT-65MB datasheet, paudiothailand.com',
    ),
    Driver(
        name='12FT-76MB', brand='P.Audio', kind='woofer', size_inch=12,
        fs=50, qts=0.4, qes=0.42, qms=8.91, vas=46.5, sd=530.9, xmax=4.8,
        re=6.2, le=0.72, pe=500, spl=97,
        cutout=283, frame=313.5, depth=137.7, bolts=8, bolt_circle=296, bolt_d=6,
        source='P.Audio 12FT-76MB datasheet, paudiothailand.com',
    ),
    Driver(
        name='15FT-100SW', brand='P.Audio', kind='sub', size_inch=15,
        fs=42, qts=0.4, qes=0.42, qms=10.07, vas=90, sd=855, xmax=7.5,
        re=5.4, le=1.25, pe=1000, spl=97,
        cutout=355, frame=386, depth=184.4, bolts=8, bolt_circle=370, bolt_d=6,
        source='P.Audio 15FT-100SW datasheet, paudiothailand.com',
    ),
    Driver(
        name='18FT-100SW', brand='P.Audio', kind='sub', size_inch=18,
        fs=35, qts=0.47, qes=0.5, qms=9.73, vas=222.9, sd=1231.6, xmax=7.5,
        re=5.6, le=1.28, pe=1300, spl=97,
        cutout=426, frame=467, depth=220, bolts=8, bolt_circle=446, bolt_d=8,
        source='P.Audio 18FT-100SW datasheet, paudiothailand.com',
    ),
    Driver(
        name='PD.121/2', brand='Precision Devices', kind='woofer', size_inch=12,
        fs=53.27, qts=0.23, qes=0.23, qms=14.66, vas=66.58, sd=530.93, xmax=2.7,
        re=5.93, le=0.42, pe=300, spl=99,
        cutout=282, frame=331, depth=112.23, bolts=4, bolt_circle=318, bolt_d=6.5,
        source='Precision Devices PD.121/2 datasheet, precision-devices.com',
    ),
    Driver(
        name='PD.123C001', brand='Precision Devices', kind='woofer', size_inch=12,
        fs=35, qts=0.144, qes=0.147, qms=7.5, vas=122, sd=547, xmax=7.5,
        re=5.5, le=2.17, pe=600, spl=99,
        cutout=282, frame=331, depth=121, bolts=4, bolt_circle=318, bolt_d=6.5,
        source='Precision Devices PD.123C001 datasheet, precision-devices.com',
    ),
    Driver(
        name='PD.124NR1', brand='Precision Devices', kind='woofer', size_inch=12,
        fs=58, qts=0.35, qes=0.37, qms=8.2, vas=49, sd=540, xmax=8.5,
        re=6.1, le=2.6, pe=1100, spl=99,
        cutout=282, frame=331, depth=146, bolts=4, bolt_circle=318, bolt_d=6.5,
        source='Precision Devices PD.124NR1 datasheet, precision-devices.com',
    ),
    Driver(
        name='PD.153C002', brand='Precision Devices', kind='woofer', size_inch=15,
        fs=38, qts=0.249, qes=0.265, qms=4.03, vas=263, sd=853, xmax=6.75,
        re=5.6, le=1.28, pe=550, spl=101,
        cutout=356, frame=408.3, depth=155, bolts=6, bolt_circle=395, bolt_d=6.5,
        source='Precision Devices PD.153C002 datasheet, precision-devices.com',
    ),
    Driver(
        name='PD.154C001', brand='Precision Devices', kind='sub', size_inch=15,
        fs=45, qts=0.311, qes=0.335, qms=4.29, vas=128, sd=897.5, xmax=8.2,
        re=6.1, le=1.8, pe=900, spl=98.5,
        cutout=356, frame=408.3, depth=154.1, bolts=6, bolt_circle=395, bolt_d=6.5,
        source='Precision Devices PD.154C001 datasheet, precision-devices.com',
    ),
    Driver(
        name='PD.1550/2', brand='Precision Devices', kind='woofer', size_inch=15,
        fs=46.17, qts=0.29, qes=0.3, qms=13.87, vas=126.39, sd=907.92, xmax=8.2,
        re=6.59, le=0.78, pe=600, spl=99,
        cutout=357, frame=408.3, depth=153.7, bolts=6, bolt_circle=395, bolt_d=6.5,
        source='Precision Devices PD.1550/2 datasheet, precision-devices.com',
    ),
    Driver(
        name='PD.1850/3', brand='Precision Devices', kind='sub', size_inch=18,
        fs=33.15, qts=0.24, qes=0.24, qms=15.42, vas=203.84, sd=1164.16, xmax=11.05,
        re=5.22, le=1.33, pe=800, spl=98,
        cutout=415, frame=474, depth=177.4, bolts=6, bolt_circle=455, bolt_d=8.5,
        source='Precision Devices PD.1850/3 datasheet, precision-devices.com',
    ),
    Driver(
        name='PD.185C001', brand='Precision Devices', kind='sub', size_inch=18,
        fs=32, qts=0.403, qes=0.423, qms=8.42, vas=302, sd=1162, xmax=10.5,
        re=5.9, le=3.8, pe=1200, spl=97,
        cutout=415, frame=474, depth=182.47, bolts=6, bolt_circle=456, bolt_d=8.5,
        source='Precision Devices PD.185C001 datasheet, precision-devices.com',
    ),
    Driver(
        name='MB10N251', brand='RCF', kind='woofer', size_inch=10,
        fs=55, qts=0.27, qes=0.29, qms=4.2, vas=39, sd=400, xmax=5,
        re=5.1, le=1.3, pe=300, spl=97,
        cutout=234, frame=260, depth=123, bolts=8, bolt_circle=243.5, bolt_d=6,
        source='RCF MB10N251 datasheet, rcf.it',
    ),
    Driver(
        name='MB12N351', brand='RCF', kind='woofer', size_inch=12,
        fs=55, qts=0.2, qes=0.21, qms=4.5, vas=61, sd=500, xmax=6,
        re=5.6, le=1.65, pe=650, spl=99,
        cutout=282, frame=320, depth=151, bolts=8, bolt_circle=298.5, bolt_d=7,
        source='RCF MB12N351 datasheet, rcf.it',
    ),
    Driver(
        name='LF15X401', brand='RCF', kind='sub', size_inch=15,
        fs=34, qts=0.29, qes=0.3, qms=7.6, vas=146, sd=900, xmax=12,
        re=5.5, le=1.3, pe=1500, spl=96.5,
        cutout=354, frame=393, depth=161, bolts=8, bolt_circle=373.5, bolt_d=7,
        source='RCF LF15X401 datasheet, rcf.it',
    ),
    Driver(
        name='MB15N351', brand='RCF', kind='woofer', size_inch=15,
        fs=42, qts=0.22, qes=0.24, qms=4, vas=191, sd=900, xmax=6,
        re=5.6, le=1.65, pe=650, spl=100,
        cutout=354, frame=393, depth=180, bolts=8, bolt_circle=373.5, bolt_d=7,
        source='RCF MB15N351 datasheet, rcf.it',
    ),
    Driver(
        name='LF18G401', brand='RCF', kind='sub', size_inch=18,
        fs=33, qts=0.29, qes=0.3, qms=7.6, vas=268, sd=1200, xmax=9,
        re=4.8, le=1.8, pe=900, spl=98,
        cutout=424, frame=465, depth=208, bolts=8, bolt_circle=444.5, bolt_d=7,
        source='RCF LF18G401 datasheet, rcf.it',
    ),
    Driver(
        name='LF18X401', brand='RCF', kind='sub', size_inch=18,
        fs=30, qts=0.3, qes=0.31, qms=7.4, vas=274, sd=1200, xmax=12,
        re=5.4, le=0.83, pe=1500, spl=97.5,
        cutout=424, frame=465, depth=208, bolts=8, bolt_circle=444.5, bolt_d=7,
        source='RCF LF18X401 datasheet, rcf.it',
    ),
    Driver(
        name='LF21N551', brand='RCF', kind='sub', size_inch=21,
        fs=35, qts=0.33, qes=0.35, qms=6.2, vas=200, sd=1700, xmax=15,
        re=5.2, le=3.2, pe=2000, spl=97,
        cutout=512, frame=547, depth=260, bolts=8, bolt_circle=527, bolt_d=7,
        source='RCF LF21N551 datasheet, rcf.it',
    ),
    Driver(
        name='8 N 2.5 PL', brand='Sica', kind='woofer', size_inch=8,
        fs=77, qts=0.3, qes=0.33, qms=4.21, vas=13.7, sd=213.8, xmax=3.5,
        re=5.6, le=0.37, pe=300, spl=96.4,
        cutout=184, frame=210, depth=90, bolts=4, bolt_circle=196, bolt_d=5.5,
        source='Sica 8 N 2.5 PL datasheet, sica.it',
    ),
    Driver(
        name='10 N 3 PL', brand='Sica', kind='woofer', size_inch=10,
        fs=51, qts=0.29, qes=0.3, qms=8.05, vas=40.5, sd=346.4, xmax=5.5,
        re=5.7, le=0.73, pe=400, spl=96.1,
        cutout=232, frame=268, depth=114.5, bolts=8, bolt_circle=247, bolt_d=6,
        source='Sica 10 N 3 PL datasheet, sica.it',
    ),
    Driver(
        name='12 N 3 PL', brand='Sica', kind='woofer', size_inch=12,
        fs=46, qts=0.3, qes=0.31, qms=7.5, vas=87.9, sd=530.9, xmax=5.5,
        re=5, le=0.8, pe=400, spl=98.5,
        cutout=284, frame=320, depth=135.4, bolts=8, bolt_circle=301, bolt_d=6,
        source='Sica 12 N 3 PL datasheet, sica.it',
    ),
    Driver(
        name='15 S 4 PL', brand='Sica', kind='sub', size_inch=15,
        fs=39.5, qts=0.32, qes=0.33, qms=15.87, vas=127.6, sd=855.3, xmax=10,
        re=5.1, le=1.38, pe=1200, spl=97.8,
        cutout=355, frame=388, depth=176.8, bolts=8, bolt_circle=371, bolt_d=6,
        source='Sica 15 S 4 PL datasheet, sica.it',
    ),
    Driver(
        name='18 S 4 PL', brand='Sica', kind='sub', size_inch=18,
        fs=36.2, qts=0.39, qes=0.42, qms=6.56, vas=189, sd=1164.2, xmax=8,
        re=5.2, le=1.35, pe=1200, spl=97.3,
        cutout=417, frame=462, depth=211, bolts=8, bolt_circle=441, bolt_d=6.5,
        source='Sica 18 S 4 PL datasheet, sica.it',
    ),
    Driver(
        name='PAW 38', brand='Visaton', kind='woofer', size_inch=15,
        fs=36, qts=0.29, qes=0.31, qms=9, vas=195, sd=898, xmax=5.5,
        re=7.2, le=2.6, pe=700, spl=92,
        cutout=358, frame=392, depth=159.4, bolts=8, bolt_circle=374, bolt_d=7,
        source='Visaton PAW 38 8 Ohm datasheet, visaton.de',
    ),
    Driver(
        name='PAW 46', brand='Visaton', kind='sub', size_inch=18,
        fs=29, qts=0.36, qes=0.38, qms=8.97, vas=325, sd=1210, xmax=4.9,
        re=6.1, le=1.5, pe=700, spl=93,
        cutout=422, frame=460, depth=202, bolts=8, bolt_circle=443, bolt_d=7,
        source='Visaton PAW 46 8 Ohm datasheet, visaton.de',
    ),
    # ---- drivers whose maker does not publish the mounting holes (Eminence, JBL and three
    # EV models): bolts=0, so the baffle gets only the cutout and `holes_note` asks the
    # builder to mark and drill the screw holes from the driver itself. An inductance the
    # sheet does not give is left at 0.
    Driver(
        name='DL12BFH', brand='Electro-Voice', kind='woofer', size_inch=12,
        fs=60.04, qts=0.307, qes=0.317, qms=9.611, vas=55.02, sd=558.6, xmax=4.06,
        re=4.4, le=0, pe=300, spl=96,
        cutout=281, frame=309.6, depth=133.4, bolts=0, bolt_circle=293.7, bolt_d=0,
        source='Electro-Voice Woofer Data Summary (EV document, copy hosted by Thomann)',
    ),
    Driver(
        name='DL15BFH', brand='Electro-Voice', kind='woofer', size_inch=15,
        fs=45.63, qts=0.291, qes=0.302, qms=7.684, vas=127.43, sd=889.9, xmax=4.06,
        re=4.9, le=0, pe=350, spl=96,
        cutout=357.2, frame=385, depth=152.4, bolts=0, bolt_circle=369.9, bolt_d=0,
        source='Electro-Voice Woofer Data Summary (EV document, copy hosted by Thomann)',
    ),
    Driver(
        name='DL18MT', brand='Electro-Voice', kind='sub', size_inch=18,
        fs=32.93, qts=0.36, qes=0.381, qms=6.264, vas=435.72, sd=1257.3, xmax=5.59,
        re=6.4, le=0, pe=400, spl=94,
        cutout=425.5, frame=460.5, depth=177.8, bolts=0, bolt_circle=441.3, bolt_d=0,
        source='Electro-Voice Woofer Data Summary (EV document, copy hosted by Thomann)',
    ),
    Driver(
        name='Beta-8A', brand='Eminence', kind='woofer', size_inch=8,
        fs=65, qts=0.38, qes=0.42, qms=4.95, vas=23.3, sd=210, xmax=3,
        re=5.99, le=0.49, pe=225, spl=95.1,
        cutout=181.1, frame=209.3, depth=88.9, bolts=0, bolt_circle=196.9, bolt_d=5.6,
        source='Eminence Beta-8A datasheet, eminence.com',
    ),
    Driver(
        name='Kappa Pro-10A', brand='Eminence', kind='woofer', size_inch=10,
        fs=46, qts=0.2, qes=0.2, qms=10.1, vas=52.2, sd=344.9, xmax=3.2,
        re=6.5, le=1.15, pe=500, spl=97,
        cutout=231.9, frame=260.4, depth=110, bolts=0, bolt_circle=247.7, bolt_d=6.9,
        source='Eminence Kappa Pro-10A datasheet, eminence.com',
    ),
    Driver(
        name='Delta-12A', brand='Eminence', kind='woofer', size_inch=12,
        fs=55, qts=0.43, qes=0.46, qms=5.27, vas=81.3, sd=519.5, xmax=2.4,
        re=6.3, le=0.74, pe=400, spl=98.3,
        cutout=281.2, frame=305.6, depth=135.9, bolts=0, bolt_circle=294.4, bolt_d=6.4,
        source='Eminence Delta-12A datasheet, eminence.com',
    ),
    Driver(
        name='Kappalite 3012LF', brand='Eminence', kind='sub', size_inch=12,
        fs=37, qts=0.32, qes=0.34, qms=6.94, vas=106.65, sd=545.4, xmax=9.1,
        re=5.6, le=0.98, pe=450, spl=95.5,
        cutout=280.9, frame=314.5, depth=152.4, bolts=0, bolt_circle=295.2, bolt_d=7.1,
        source='Eminence Kappalite 3012LF datasheet, eminence.com',
    ),
    Driver(
        name='Kappa-15A', brand='Eminence', kind='woofer', size_inch=15,
        fs=33, qts=0.32, qes=0.33, qms=8.9, vas=321.3, sd=856.3, xmax=4,
        re=5.22, le=1.05, pe=450, spl=100.5,
        cutout=352.3, frame=385.1, depth=155.7, bolts=0, bolt_circle=369.8, bolt_d=6.4,
        source='Eminence Kappa-15A datasheet, eminence.com',
    ),
    Driver(
        name='Kappalite 3015LF', brand='Eminence', kind='sub', size_inch=15,
        fs=44, qts=0.46, qes=0.48, qms=8.97, vas=150.9, sd=881.1, xmax=9.6,
        re=5.5, le=0.93, pe=450, spl=98.4,
        cutout=356.4, frame=389.1, depth=184.2, bolts=0, bolt_circle=369.8, bolt_d=7.1,
        source='Eminence Kappalite 3015LF datasheet, eminence.com',
    ),
    Driver(
        name='Sigma Pro-18A-2', brand='Eminence', kind='sub', size_inch=18,
        fs=28, qts=0.29, qes=0.3, qms=8.28, vas=441.2, sd=1140, xmax=6.1,
        re=6.29, le=1.9, pe=650, spl=99,
        cutout=420.6, frame=457.2, depth=207, bolts=0, bolt_circle=438.2, bolt_d=7.1,
        source='Eminence Sigma Pro-18A-2 datasheet, eminence.com',
    ),
    Driver(
        name='2206H', brand='JBL', kind='woofer', size_inch=12,
        fs=52, qts=0.32, qes=0.34, qms=4.5, vas=62, sd=550, xmax=7.5,
        re=5.3, le=1.5, pe=600, spl=95,
        cutout=280, frame=311, depth=127, bolts=0, bolt_circle=294, bolt_d=0,
        source='JBL Professional 2206H/J datasheet, jblpro.com',
    ),
    Driver(
        name='2226H', brand='JBL', kind='woofer', size_inch=15,
        fs=40, qts=0.31, qes=0.33, qms=5, vas=175, sd=880, xmax=7.6,
        re=5, le=1.75, pe=600, spl=97,
        cutout=355, frame=388, depth=137, bolts=0, bolt_circle=370, bolt_d=0,
        source='JBL Professional 2226G/H/J datasheet, jblpro.com',
    ),
    Driver(
        name='2241H', brand='JBL', kind='sub', size_inch=18,
        fs=35, qts=0.4, qes=0.43, qms=5.7, vas=310, sd=1240, xmax=7.6,
        re=5, le=1.75, pe=600, spl=98,
        cutout=427, frame=464, depth=191, bolts=0, bolt_circle=441, bolt_d=0,
        source='JBL Professional 2241G/H datasheet, jblpro.com',
    ),
    # ---- midbass drivers for the horn-loaded top: high efficiency, low mass and a Qts well
    # under 0.5, the figures a horn likes; the 2012H is a compression driver of the old school,
    # a big cone for a horn mouth, and its sheet gives no bolt hole.
    Driver(
        name='8NT-65MB', brand='P.Audio', kind='midbass', size_inch=8,
        fs=75, qts=0.46, qes=0.5, qms=5.25, vas=7.7, sd=213.8, xmax=3.75,
        re=6.5, le=0.35, pe=300, spl=96,
        cutout=185.3, frame=220, depth=102, bolts=8, bolt_circle=219, bolt_d=6.5,
        source='P.Audio 8NT-65MB datasheet, paudiothailand.com',
    ),
    Driver(
        name='MB8N251', brand='RCF', kind='midbass', size_inch=8,
        fs=68, qts=0.25, qes=0.26, qms=4.6, vas=13, sd=200, xmax=5,
        re=5.1, le=1.3, pe=300, spl=96,
        cutout=185, frame=239, depth=102, bolts=4, bolt_circle=224, bolt_d=7,
        source='RCF MB8N251 datasheet, rcf.it',
    ),
    Driver(
        name='PD.103NR1', brand='Precision Devices', kind='midbass', size_inch=10,
        fs=65, qts=0.212, qes=0.22, qms=5.95, vas=36, sd=362, xmax=7.5,
        re=5.5, le=1.2, pe=700, spl=100,
        cutout=228, frame=278.04, depth=131.7, bolts=4, bolt_circle=271, bolt_d=6.5,
        source='Precision Devices PD.103NR1 datasheet, precision-devices.com'
               ' (cutout: the chassis shoulder diameter; bolt: M6 clearance)',
    ),
    Driver(
        name='2012H', brand='JBL', kind='midbass', size_inch=10,
        fs=61, qts=0.21, qes=0.22, qms=4, vas=31, sd=310, xmax=5,
        re=4.7, le=0, pe=300, spl=100,
        cutout=229, frame=261, depth=117, bolts=0, bolt_circle=245, bolt_d=0,
        source='JBL Professional 2012H datasheet, jblpro.com',
    ),
]


# --------------------------------------------------------------------------
#  the passive radiator
# --------------------------------------------------------------------------

#: setting that holds the radiators the user added as JSON
SETTING_RADIATORS = "speaker_radiators"


@dataclass
class PassiveRadiator:
    """One passive radiator: a cone without a motor, with only what a box asks for.

    Units as for a driver: hertz, litre, cm2, gram and millimetre. A maker rarely gives the
    resonance of a radiator; what the sheet does give is the moving mass and the compliance of
    the suspension, and from those the resonance follows, so ``fs`` may stay 0 and
    ``radiator_fs`` works it out. A sheet that does give it is kept as it is and checked
    against the rest. ``mms`` is the mass of the diaphragm alone, without the added grams that
    tune the box.
    """

    name: str = ""
    brand: str = ""
    size_inch: float = 8.0
    fs: float = 0.0            # Hz, 0 = the one the mass and the spring give
    mms: float = 0.0           # g, moving mass of the diaphragm, without the added mass
    vas: float = 0.0           # litre, the compliance of the suspension
    qms: float = 0.0           # the damping of the surround
    sd: float = 0.0            # cm2, area of the diaphragm
    xmax: float = 0.0          # mm, one way
    cutout: float = 0.0        # mm, the hole the radiator sits in
    frame: float = 0.0         # mm, outer diameter of the frame
    depth: float = 0.0         # mm, depth behind the panel
    bolts: int = 8
    bolt_circle: float = 0.0   # mm, diameter of the circle the screws lie on
    bolt_d: float = 6.0        # mm, diameter of one bolt hole
    source: str = ""           # datasheet title and year

    @property
    def label(self) -> str:
        """One line for the comboboxes of the dialog."""
        brand = f"{self.brand} " if self.brand else ""
        return tr("{brand}{name} ({size}, {fs} Hz)").format(
            brand=brand, name=self.name, size=f'{self.size_inch:g}"',
            fs=f"{radiator_fs(self):g}",
        )

    # ----------------------------------------------------------- (de)serialise

    def to_dict(self) -> dict:
        """Plain dict for the setting; every value a str, int or float."""
        return {
            "name": self.name,
            "brand": self.brand,
            "size_inch": self.size_inch,
            "fs": self.fs,
            "mms": self.mms,
            "vas": self.vas,
            "qms": self.qms,
            "sd": self.sd,
            "xmax": self.xmax,
            "cutout": self.cutout,
            "frame": self.frame,
            "depth": self.depth,
            "bolts": self.bolts,
            "bolt_circle": self.bolt_circle,
            "bolt_d": self.bolt_d,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "PassiveRadiator":
        """Radiator from a dict as made by to_dict; a missing key keeps default.

        As tolerant as ``Driver.from_dict``: a number that stands as text is read and one that
        is no number at all becomes 0, so one bad field does not lose the whole radiator.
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
        return cls(**fields)


def computed_radiator_fs(radiator: PassiveRadiator) -> float:
    """The resonance that follows from the mass and the spring of a radiator (0 without data).

    The suspension of a radiator is a compliance as that of a driver, so the equation of Small
    is the same one: `Cms = Vas / (rho c^2 Sd^2)` and `fs = 1 / (2 pi sqrt(Mms Cms))`.
    """
    if radiator.mms <= 0 or radiator.vas <= 0 or radiator.sd <= 0:
        return 0.0
    rho, c_air = air()
    cms = (radiator.vas / 1000.0) / (rho * c_air ** 2 * (radiator.sd / 10000.0) ** 2)
    return 1.0 / (2.0 * math.pi * math.sqrt(radiator.mms / 1000.0 * cms))


def radiator_fs(radiator: PassiveRadiator) -> float:
    """The resonance of a radiator: the figure of the sheet, or the one its data give."""
    return radiator.fs if radiator.fs > 0 else computed_radiator_fs(radiator)


def radiator_problems(radiator: PassiveRadiator) -> list[str]:
    """Warnings about the data of a radiator; empty when everything that is needed is there.

    Never an error: a radiator of which only the mass and the area are known still designs a
    box, the user only sees what could not be checked or what disagrees.
    """
    out: list[str] = []
    if not radiator.name.strip():
        out.append(tr("The radiator has no name."))
    if radiator.sd <= 0:
        out.append(tr("Without the area of the diaphragm Volura cannot say how far the "
                      "radiator has to travel."))
    if radiator.mms <= 0:
        out.append(tr("Without the moving mass of the radiator there is nothing to tune."))
    if radiator.vas <= 0:
        out.append(tr("Without the suspension of the radiator there is nothing to tune."))
    given, check = radiator.fs, computed_radiator_fs(radiator)
    if given > 0 and check > 0 and abs(given - check) / check > PARAMETER_SPAN:
        out.append(tr("Fs of the datasheet ({given} Hz) is over 10% away from the one of the "
                      "mass and the suspension of this radiator ({check} Hz).").format(
                          given=f"{given:g}", check=f"{check:.1f}"))
    return out


def radiators_to_json(radiators: list[PassiveRadiator]) -> str:
    """The radiators as the JSON text of the setting."""
    return json.dumps([r.to_dict() for r in radiators], ensure_ascii=False)


def radiators_from_json(text: str) -> list[PassiveRadiator]:
    """Radiators from the JSON text of the setting; unusable input gives []."""
    if not text:
        return []
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        return []
    if not isinstance(data, list):
        return []
    out = []
    for item in data:
        if isinstance(item, dict):
            radiator = PassiveRadiator.from_dict(item)
            if radiator.name:
                out.append(radiator)
    return out


#: Radiators Volura knows by name, each with the figures of its maker's product page. Those
#: pages give no bolt circle, so the screw holes are left to the user (`bolt_circle` 0 drills
#: none): measure the radiator, or check the holes by hand before cutting.
_DAYTON_PR = "Dayton Audio {0} Designer Series Passive Radiator, product page daytonaudio.com (2026)"
KNOWN_RADIATORS: list[PassiveRadiator] = [
    PassiveRadiator(
        name="DS175-PR", brand="Dayton Audio", size_inch=6.5, fs=24.5, mms=36.6, vas=27.1,
        qms=5.57, sd=128.7, xmax=8.0, cutout=143.0, frame=176.28, depth=47.75, bolts=5,
        bolt_circle=0.0, bolt_d=0.0, source=_DAYTON_PR.format("DS175-PR"),
    ),
    PassiveRadiator(
        # the page gives Xmax 10 mm in its text and 11 mm in its table: the smaller one
        name="DS215-PR", brand="Dayton Audio", size_inch=8.0, fs=23.3, mms=68.8, vas=43.1,
        qms=7.34, sd=211.2, xmax=10.0, cutout=180.0, frame=216.0, depth=58.0, bolts=5,
        bolt_circle=0.0, bolt_d=0.0, source=_DAYTON_PR.format("DS215-PR"),
    ),
    PassiveRadiator(
        name="DS270-PR", brand="Dayton Audio", size_inch=10.0, fs=21.9, mms=88.4, vas=105.8,
        qms=3.98, sd=353.0, xmax=11.0, cutout=227.0, frame=270.0, depth=71.4, bolts=5,
        bolt_circle=0.0, bolt_d=0.0, source=_DAYTON_PR.format("DS270-PR"),
    ),
    PassiveRadiator(
        name="DS315-PR", brand="Dayton Audio", size_inch=12.0, fs=18.6, mms=147.1, vas=162.4,
        qms=4.27, sd=480.0, xmax=13.0, cutout=272.0, frame=314.0, depth=89.0, bolts=5,
        bolt_circle=0.0, bolt_d=0.0, source=_DAYTON_PR.format("DS315-PR"),
    ),
]


def known_radiators() -> list[PassiveRadiator]:
    """A copy of the built-in radiators, in the order of the combobox."""
    return [replace(r) for r in KNOWN_RADIATORS]


def find_radiator(name: str,
                  extra: list[PassiveRadiator] | None = None) -> PassiveRadiator | None:
    """The known (or extra) radiator with this name; None when there is none."""
    for radiator in list(KNOWN_RADIATORS) + list(extra or []):
        if radiator.name == name:
            return replace(radiator)
    return None


def default_radiator() -> PassiveRadiator:
    """The radiator the dialog falls back on: the 8" one."""
    return replace(KNOWN_RADIATORS[1])
