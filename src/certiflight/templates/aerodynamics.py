from __future__ import annotations

import math

from ..physics import (
    PI,
    G,
    isa_density,
    isa_temperature,
    sqrt,
    sutherland_viscosity,
)
from ..units import G0
from .base import Param, Template


def wing_loading_center(m_kg: float) -> float:
    """Typical wing loading [kg/m^2]: ~60 for a 1 t light aircraft, ~440 for a 300 t airliner."""
    return 60.0 * (m_kg / 1000.0) ** 0.35


MASS = Param("m", 600, 300_000, "kg", ("lb",), sig=3, log=True)
WING_AREA = Param(
    "S",
    lambda c: c["m"] / (1.3 * wing_loading_center(c["m"])),
    lambda c: c["m"] / (0.77 * wing_loading_center(c["m"])),
    "m**2",
    ("ft**2",),
    sig=3,
)


def _speed_bounds_for_cl(rho_of, cl_hi: float, cl_lo: float):
    """Bounds on true airspeed that put the level-flight CL inside [cl_lo, cl_hi]."""

    def lo(c):
        return math.sqrt(2 * c["m"] * G / (rho_of(c) * c["S"] * cl_hi))

    def hi(c):
        return math.sqrt(2 * c["m"] * G / (rho_of(c) * c["S"] * cl_lo))

    return lo, hi


_rho_from_alt = lambda c: isa_density(c["h"]).m_as("kg/m**3")  # noqa: E731
_rho_given = lambda c: c["rho"]  # noqa: E731

V_LO_ALT, V_HI_ALT = _speed_bounds_for_cl(_rho_from_alt, 0.9, 0.25)
V_LO_RHO, V_HI_RHO = _speed_bounds_for_cl(_rho_given, 0.9, 0.25)


def _cl(q, rho):
    return (2 * q.m * G0 / (rho * q.V**2 * q.S)).to("dimensionless")


def _drag(q):
    cl = _cl(q, q.rho)
    cd = q.CD0 + cl**2 / (PI * q.e * q.AR)
    return 0.5 * q.rho * q.V**2 * q.S * cd


def _reynolds(q):
    T = isa_temperature(q.h)
    return (isa_density(q.h) * q.V * q.c / sutherland_viscosity(T)).to("dimensionless")


TEMPLATES = [
    Template(
        id="dynamic_pressure",
        family="aerodynamics",
        difficulty=1,
        params=(
            Param("rho", 0.3, 1.225, "kg/m**3", ("slug/ft**3",), sig=3),
            Param("V", 30, 260, "m/s", ("kt", "ft/s"), sig=3),
        ),
        phrasings=(
            "Air with a density of {rho} flows past a wing at {V}. What is the dynamic pressure?",
            "An aircraft flies at a true airspeed of {V} through air of density {rho}. Compute the free-stream dynamic pressure.",
            "Find the dynamic pressure for a flow speed of {V} and an air density of {rho}.",
        ),
        answer_name="dynamic pressure",
        answer_units=("Pa", "kPa", "lbf/ft**2"),
        solve=lambda q: 0.5 * q.rho * q.V**2,
    ),
    Template(
        id="lift_coefficient_cruise",
        family="aerodynamics",
        difficulty=2,
        params=(
            MASS,
            WING_AREA,
            Param("h", 0, 12_500, "m", ("ft",), sig=3),
            Param("V", V_LO_ALT, V_HI_ALT, "m/s", ("kt",), sig=3),
        ),
        phrasings=(
            "An aircraft with a mass of {m} and a wing area of {S} is in steady level flight at a true airspeed of {V} at a geopotential altitude of {h} (ISA). What lift coefficient is required?",
            "In steady, level, unaccelerated flight at {h} on an ISA day, an airplane of mass {m} flies at {V} true airspeed. Its reference wing area is {S}. Compute the lift coefficient.",
            "Find the cruise lift coefficient of a {m} aircraft with {S} of wing area flying level at {V} TAS at {h} in the standard atmosphere.",
        ),
        answer_name="lift coefficient",
        answer_units=("dimensionless",),
        solve=lambda q: _cl(q, isa_density(q.h)),
        valid=lambda q: 0.2 < _cl(q, isa_density(q.h)).m < 1.0 and q.V.m_as("m/s") < 300,
    ),
    Template(
        id="stall_speed",
        family="aerodynamics",
        difficulty=2,
        params=(
            MASS,
            WING_AREA,
            Param("h", 0, 3_000, "m", ("ft",), sig=2),
            Param("CLmax", 1.3, 2.8, "dimensionless", sig=2),
        ),
        phrasings=(
            "An aircraft with a mass of {m}, a wing area of {S} and a maximum lift coefficient of {CLmax} is at a geopotential altitude of {h} (ISA). What is its 1-g stall speed (true airspeed)?",
            "Compute the level-flight stall speed (TAS) of an airplane of mass {m} with {S} of wing area and CL,max = {CLmax}, flying at {h} on an ISA day.",
            "What is the stall speed in straight and level flight for a {m} aircraft (wing area {S}, CLmax {CLmax}) at an ISA altitude of {h}? Report true airspeed.",
        ),
        answer_name="stall speed",
        answer_units=("m/s", "kt"),
        solve=lambda q: sqrt(2 * q.m * G0 / (isa_density(q.h) * q.S * q.CLmax)),
    ),
    Template(
        id="drag_level_flight",
        family="aerodynamics",
        difficulty=2,
        params=(
            Param("rho", 0.35, 1.225, "kg/m**3", ("slug/ft**3",), sig=3),
            MASS,
            WING_AREA,
            Param("V", V_LO_RHO, V_HI_RHO, "m/s", ("kt",), sig=3),
            Param("AR", 6, 12, "dimensionless", sig=3),
            Param("e", 0.7, 0.9, "dimensionless", sig=2),
            Param("CD0", 0.015, 0.035, "dimensionless", sig=2),
        ),
        phrasings=(
            "An aircraft of mass {m} with wing area {S}, aspect ratio {AR}, Oswald efficiency factor {e} and zero-lift drag coefficient {CD0} flies level at {V} in air of density {rho}. Using the parabolic drag polar CD = CD0 + CL^2/(pi e AR), what is the total drag?",
            "A {m} airplane is in steady level flight at a true airspeed of {V} where the air density is {rho}. Wing area is {S}, AR = {AR}, e = {e}, CD0 = {CD0}. Assuming a parabolic drag polar, find the drag force.",
            "Compute the total drag of an aircraft in level flight given: mass {m}, wing area {S}, true airspeed {V}, air density {rho}, aspect ratio {AR}, Oswald factor {e}, CD0 = {CD0}. Use CD = CD0 + CL^2/(pi e AR).",
        ),
        answer_name="drag force",
        answer_units=("kN", "N", "lbf"),
        solve=_drag,
        valid=lambda q: 0.2 < _cl(q, q.rho).m < 1.0 and q.V.m_as("m/s") < 300,
    ),
    Template(
        id="max_lift_to_drag",
        family="aerodynamics",
        difficulty=1,
        params=(
            Param("AR", 5, 14, "dimensionless", sig=3),
            Param("e", 0.7, 0.9, "dimensionless", sig=2),
            Param("CD0", 0.012, 0.04, "dimensionless", sig=2),
        ),
        phrasings=(
            "An aircraft has a parabolic drag polar with CD0 = {CD0}, aspect ratio {AR} and Oswald efficiency {e}. What is its maximum lift-to-drag ratio?",
            "Find (L/D)max for a wing-body with zero-lift drag coefficient {CD0}, aspect ratio {AR} and span efficiency factor {e}, assuming CD = CD0 + CL^2/(pi e AR).",
            "Given CD0 = {CD0}, AR = {AR} and e = {e}, compute the maximum lift-to-drag ratio of the aircraft.",
        ),
        answer_name="maximum lift-to-drag ratio",
        answer_units=("dimensionless",),
        solve=lambda q: 0.5 * sqrt(PI * q.e * q.AR / q.CD0),
    ),
    Template(
        id="reynolds_number",
        family="aerodynamics",
        difficulty=3,
        params=(
            Param("h", 0, 12_000, "m", ("ft",), sig=3),
            Param("V", 40, 260, "m/s", ("kt",), sig=3),
            Param("c", 0.5, 8, "m", ("ft",), sig=2),
        ),
        phrasings=(
            "A wing with a mean aerodynamic chord of {c} flies at {V} true airspeed at a geopotential altitude of {h} (ISA). Using Sutherland's law mu = 1.458e-6 * T^1.5 / (T + 110.4) Pa·s, what is the chord Reynolds number?",
            "Compute the Reynolds number based on a chord of {c} for flight at {V} TAS at {h} on an ISA day. Take the viscosity from Sutherland's law, mu = 1.458e-6 * T^1.5 / (T + 110.4) Pa·s with T in K.",
            "On a standard day at {h}, an airfoil section with chord {c} moves at {V}. With mu = 1.458e-6 * T^1.5 / (T + 110.4) Pa·s (Sutherland), find the Reynolds number.",
        ),
        answer_name="Reynolds number",
        answer_units=("dimensionless",),
        solve=_reynolds,
        rtol=0.02,
    ),
]
