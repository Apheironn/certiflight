"""Held-out templates. They never appear in train/val/test_id.

Two kinds, reported separately:
  * composition: chains skills that each appear in training templates
  * novel_formula: needs a formula no training template uses
"""

from __future__ import annotations

from ..physics import PI, cos, isa_density, isa_pressure, isa_speed_of_sound, ln, sqrt
from ..units import G0
from .aerodynamics import MASS, WING_AREA
from .base import Param, Template
from .performance import FUEL_JET, LD_JET, M0_JET, TSFC, _fuel_ok
from .structures import YOUNG


def _tube_inertia(q):
    di = q.do - 2 * q.t
    return PI * (q.do**4 - di**4) / 64


TEMPLATES = [
    Template(
        id="fuselage_hoop_stress",
        family="structures",
        difficulty=3,
        params=(
            Param("hc", 1_500, 2_450, "m", ("ft",), sig=2),
            Param("hz", 9_000, 13_000, "m", ("ft",), sig=3),
            Param("r", 1.0, 3.0, "m", ("ft",), sig=2),
            Param("t", 1.0, 3.0, "mm", ("inch",), sig=2),
        ),
        phrasings=(
            "A pressurised fuselage is a thin-walled cylinder of radius {r} with a skin thickness of {t}. The cabin is held at the ISA pressure of an altitude of {hc} while the aircraft cruises at {hz} (ISA). What is the hoop stress in the skin due to the pressure differential?",
            "Cabin altitude {hc}, cruise altitude {hz}, both in the International Standard Atmosphere. The fuselage radius is {r} and the skin is {t} thick. Using thin-wall theory, find the skin hoop stress caused by cabin pressurisation.",
            "Find the circumferential skin stress of a cylindrical fuselage (radius {r}, thickness {t}) flying at an ISA altitude of {hz} with a cabin altitude of {hc}.",
        ),
        answer_name="hoop stress",
        answer_units=("MPa", "ksi"),
        solve=lambda q: (isa_pressure(q.hc) - isa_pressure(q.hz)) * q.r / q.t,
        rtol=0.02,
        tags=("composition",),
    ),
    Template(
        id="banked_stall_speed",
        family="aerodynamics",
        difficulty=3,
        params=(
            MASS,
            WING_AREA,
            Param("h", 0, 3_000, "m", ("ft",), sig=2),
            Param("CLmax", 1.3, 2.8, "dimensionless", sig=2),
            Param("phi", 15, 60, "deg", sig=2),
        ),
        phrasings=(
            "An aircraft of mass {m} with wing area {S} and CLmax = {CLmax} flies a level coordinated turn at {phi} of bank at a geopotential altitude of {h} (ISA). What is its stall speed (TAS) in the turn?",
            "Compute the accelerated stall speed (true airspeed) of a {m} airplane (wing area {S}, maximum lift coefficient {CLmax}) in a level turn with {phi} bank at {h} on an ISA day.",
            "At an ISA altitude of {h}, a pilot holds a {phi} bank in a level turn. The airplane has a mass of {m}, {S} of wing area and CLmax of {CLmax}. Find the stall speed in this turn, as true airspeed.",
        ),
        answer_name="stall speed",
        answer_units=("m/s", "kt"),
        solve=lambda q: sqrt(2 * q.m * G0 / (cos(q.phi) * isa_density(q.h) * q.S * q.CLmax)),
        rtol=0.02,
        tags=("composition",),
    ),
    Template(
        id="breguet_mach_range",
        family="performance",
        difficulty=3,
        params=(
            Param("M", 0.7, 0.86, "dimensionless", sig=2),
            Param("h", 9_000, 12_500, "m", ("ft",), sig=3),
            TSFC,
            LD_JET,
            M0_JET,
            FUEL_JET,
        ),
        phrasings=(
            "A jet cruises at Mach {M} at a geopotential altitude of {h} on an ISA day with L/D = {LD} and TSFC = {c}. Cruise starts at {m0} and burns {mf} of fuel. Using the Breguet range equation, what is the range?",
            "Estimate the Breguet cruise range of an airliner flying Mach {M} at {h} (ISA). L/D: {LD}. TSFC: {c}. Initial cruise mass: {m0}. Cruise fuel: {mf}.",
            "Find the cruise range for constant Mach {M} at an ISA altitude of {h}, with L/D of {LD}, engine TSFC of {c}, start-of-cruise mass {m0} and {mf} of fuel burned.",
        ),
        answer_name="cruise range",
        answer_units=("km", "nmi"),
        solve=lambda q: q.M * isa_speed_of_sound(q.h) / (q.c * G0) * q.LD * ln(q.m0 / (q.m0 - q.mf)),
        valid=_fuel_ok,
        rtol=0.02,
        tags=("composition",),
    ),
    Template(
        id="euler_buckling_tube",
        family="structures",
        difficulty=3,
        params=(
            Param("L", 0.5, 3, "m", ("ft",), sig=2),
            Param("do", 20, 100, "mm", ("inch",), sig=2),
            Param("t", 1, 5, "mm", ("inch",), sig=2),
            YOUNG,
        ),
        phrasings=(
            "A pin-ended strut of length {L} is a thin circular tube with an outer diameter of {do} and a wall thickness of {t}, made of a material with E = {E}. What is its Euler critical buckling load?",
            "Compute the Euler buckling load of a tubular column (pinned at both ends) with length {L}, outer diameter {do}, wall thickness {t} and Young's modulus {E}.",
            "A landing-gear brace is modelled as a pinned-pinned column: circular tube, OD {do}, wall {t}, length {L}, E = {E}. Find the critical buckling load.",
        ),
        answer_name="critical buckling load",
        answer_units=("kN", "lbf"),
        solve=lambda q: PI**2 * q.E * _tube_inertia(q) / q.L**2,
        valid=lambda q: (q.t / q.do).m_as("dimensionless") < 0.25,
        tags=("novel_formula",),
    ),
]
