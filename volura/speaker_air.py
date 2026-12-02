"""The air the cabinet is calculated in: temperature, humidity and pressure.

No Qt in this file. The lumped model of ``speaker_box`` needs two numbers of the air - the
speed of sound `c` and the density `rho` - and until now both were fixed at the values of
a room at 20 degrees. That is a little cool for a living room and far off for a car or a
workshop, and it is wrong at the altitude of Mexico City; a cabinet tuned for one state of
the air plays a little lower or higher in another. The port length follows `c`, the box
spring follows `rho c^2`, and the resonance of the driver in its box follows both.

**The density** is the ideal gas mixture of the dry part of the air and its water vapour,
`rho = p_d / (R_d T) + p_v / (R_v T)`, with the saturation pressure of the vapour from the
empirical Magnus formula. Wet air is *lighter* than dry air, because water vapour
(18 g/mol) displaces dry air (29 g/mol); on a hot humid day the density is a percent below
what it is in a cool dry room.

**The speed of sound** is the dry-air law `c = 331.3 sqrt(1 + t / 273.15)`. The humidity is
left out of it on purpose: over the band a cabinet plays it is under 0.2 % for every
humidity one meets indoors, while the density term above is worth a whole percent, so the
temperature carries the effect and the formulas stay readable.

Both numbers are expressed *relative to a reference state* - 20 degrees, 50 %, 1013.25 hPa -
and that reference is the constants `RHO` and `C_AIR` the models have always used. A cabinet
calculated with the default air is therefore calculated with exactly the numbers it always
had, and only a change of the state moves a result.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

#: gas constants of dry air and of water vapour, J/(kg K)
R_DRY = 287.05
R_VAPOUR = 461.495

#: the state the constants of ``speaker_box`` stand for: a room at 20 degrees, 50 % and
#: normal pressure at sea level
T_REFERENCE = 20.0
H_REFERENCE = 50.0
P_REFERENCE = 1013.25

#: kg/m3 and m/s of that reference state, which are ``speaker_box.RHO`` and ``speaker_box.C_AIR``
RHO_REFERENCE = 1.204
C_REFERENCE = 343.0

#: the kelvin below which the formulas are not trusted any more; the air of a room or a car
#: never comes near it, and it keeps a silly temperature out of a square root of a negative
KELVIN_MIN = 1.0

#: hPa, the lowest pressure the model is trusted at; the highest place on earth sits far above
P_MIN = 100.0


def vapour_pressure(temp_c: float) -> float:
    """Saturation pressure of the water vapour of the air, in Pa (Magnus formula)."""
    return 610.94 * math.exp(17.625 * temp_c / (temp_c + 243.04))


def _kelvin(temp_c: float) -> float:
    """The temperature in kelvin, kept inside the range the formulas are meant for."""
    return max(float(temp_c) + 273.15, KELVIN_MIN)


def c_of(temp_c: float) -> float:
    """Speed of sound in m/s of dry air at `temp_c` degrees, relative to the reference."""
    return C_REFERENCE * math.sqrt(_kelvin(temp_c) / _kelvin(T_REFERENCE))


def rho_of(temp_c: float, humidity: float = H_REFERENCE,
           pressure_hpa: float = P_REFERENCE) -> float:
    """Density in kg/m3 of moist air, relative to the reference state.

    The humidity is clipped to what air can be, and the pressure to what the atmosphere
    offers; an empty or silly value never reaches a division.
    """
    def density(t: float, h: float, p_hpa: float) -> float:
        p = max(float(p_hpa), P_MIN) * 100.0
        pv = min(max(float(h), 0.0), 100.0) / 100.0 * vapour_pressure(t)
        k = _kelvin(t)
        return max(p - pv, 0.0) / (R_DRY * k) + pv / (R_VAPOUR * k)

    return (RHO_REFERENCE * density(temp_c, humidity, pressure_hpa)
            / density(T_REFERENCE, H_REFERENCE, P_REFERENCE))


@dataclass(frozen=True)
class Air:
    """The air of a calculation: temperature in degrees Celsius, humidity in %, pressure in
    hPa. The default is the room the models were always calculated in. Frozen, so a design
    can share one air with another design and still be a copy of it."""

    temp_c: float = T_REFERENCE
    humidity: float = H_REFERENCE
    pressure_hpa: float = P_REFERENCE

    @property
    def c(self) -> float:
        """Speed of sound in m/s."""
        return c_of(self.temp_c)

    @property
    def rho(self) -> float:
        """Density of the moist air in kg/m3."""
        return rho_of(self.temp_c, self.humidity, self.pressure_hpa)

    def __str__(self) -> str:
        return f"{self.c:.1f} m/s, {self.rho:.4f} kg/m3"


#: the air of every design that says nothing about the room it stands in
DEFAULT = Air()
