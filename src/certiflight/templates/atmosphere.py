from __future__ import annotations

from ..physics import isa_density, isa_pressure, isa_speed_of_sound
from .base import Param, Template

ALT = Param("h", 0, 20_000, "m", ("ft",), sig=3)

TEMPLATES = [
    Template(
        id="isa_density",
        family="atmosphere",
        difficulty=1,
        params=(ALT,),
        phrasings=(
            "Using the International Standard Atmosphere (ISA), what is the air density at a geopotential altitude of {h}?",
            "An aircraft flies at {h} on a standard (ISA) day. What is the ambient air density?",
            "Compute the ISA air density at an altitude of {h}.",
        ),
        answer_name="air density",
        answer_units=("kg/m**3", "slug/ft**3"),
        solve=lambda q: isa_density(q.h),
    ),
    Template(
        id="isa_pressure",
        family="atmosphere",
        difficulty=1,
        params=(ALT,),
        phrasings=(
            "Using the International Standard Atmosphere (ISA), what is the static pressure at a geopotential altitude of {h}?",
            "What is the ambient static pressure at {h} on an ISA day?",
            "A probe is at an altitude of {h} in the standard atmosphere. Find the static pressure there.",
        ),
        answer_name="static pressure",
        answer_units=("kPa", "hPa", "psi"),
        solve=lambda q: isa_pressure(q.h),
    ),
    Template(
        id="speed_of_sound",
        family="atmosphere",
        difficulty=1,
        params=(ALT,),
        phrasings=(
            "What is the speed of sound at a geopotential altitude of {h} in the International Standard Atmosphere?",
            "Find the local speed of sound for an aircraft at {h} on a standard (ISA) day.",
            "Assuming ISA conditions and air as an ideal gas with gamma = 1.4, compute the speed of sound at {h}.",
        ),
        answer_name="speed of sound",
        answer_units=("m/s", "kt", "ft/s"),
        solve=lambda q: isa_speed_of_sound(q.h),
    ),
    Template(
        id="mach_to_tas",
        family="atmosphere",
        difficulty=2,
        params=(
            Param("h", 0, 15_000, "m", ("ft",), sig=3),
            Param("M", 0.3, 0.89, "dimensionless", sig=2),
        ),
        phrasings=(
            "An aircraft cruises at Mach {M} at a geopotential altitude of {h} on an ISA day. What is its true airspeed?",
            "On a standard (ISA) day, a jet flies at {h} with a Mach number of {M}. Find its true airspeed.",
            "Convert Mach {M} at an ISA altitude of {h} to true airspeed.",
        ),
        answer_name="true airspeed",
        answer_units=("m/s", "kt", "km/h"),
        solve=lambda q: q.M * isa_speed_of_sound(q.h),
    ),
]
