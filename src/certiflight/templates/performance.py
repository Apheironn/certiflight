from __future__ import annotations

from ..physics import G, ln, tan
from ..units import G0
from .aerodynamics import MASS
from .base import Param, Template

TSFC = Param("c", 13, 20, "mg/(N*s)", ("lb/(lbf*h)",), sig=3)  # ~0.46-0.71 lb/(lbf h)
LD_JET = Param("LD", 14, 21, "dimensionless", sig=3)
M0_JET = Param("m0", 20_000, 400_000, "kg", ("lb",), sig=3, log=True)
FUEL_JET = Param("mf", lambda c: 0.08 * c["m0"], lambda c: 0.45 * c["m0"], "kg", ("lb",), sig=3)
SPEED_FAST = Param("V", 40, 250, "m/s", ("kt",), sig=3)
BANK = Param("phi", 15, 60, "deg", sig=2)


def _fuel_ok(q) -> bool:
    return 0.0 < (q.mf / q.m0).m_as("dimensionless") < 0.5


def _breguet_jet(q):
    return q.V / (q.c * G0) * q.LD * ln(q.m0 / (q.m0 - q.mf))


TEMPLATES = [
    Template(
        id="breguet_jet_range",
        family="performance",
        difficulty=2,
        params=(
            Param("V", 200, 260, "m/s", ("kt", "km/h"), sig=3),
            TSFC,
            LD_JET,
            M0_JET,
            FUEL_JET,
        ),
        phrasings=(
            "A jet transport cruises at a constant true airspeed of {V} with a lift-to-drag ratio of {LD}. Its engines have a thrust-specific fuel consumption of {c}. Cruise starts at a mass of {m0} and {mf} of fuel is burned. Using the Breguet range equation, what is the cruise range?",
            "Estimate the cruise range of a jet aircraft using the Breguet equation. Initial cruise mass: {m0}. Fuel burned in cruise: {mf}. True airspeed: {V}. L/D: {LD}. TSFC: {c}.",
            "With TSFC = {c}, L/D = {LD} and a cruise TAS of {V}, how far can a jet fly if it starts cruise at {m0} and uses {mf} of fuel? Use the Breguet range equation for constant speed and L/D.",
        ),
        answer_name="cruise range",
        answer_units=("km", "nmi"),
        solve=_breguet_jet,
        valid=_fuel_ok,
    ),
    Template(
        id="breguet_prop_range",
        family="performance",
        difficulty=2,
        params=(
            Param("eta", 0.75, 0.88, "dimensionless", sig=2),
            Param("bsfc", 0.2, 0.32, "kg/(kW*h)", ("lb/(hp*h)",), sig=3),
            Param("LD", 10, 18, "dimensionless", sig=3),
            Param("m0", 1_000, 30_000, "kg", ("lb",), sig=3, log=True),
            Param("mf", lambda c: 0.05 * c["m0"], lambda c: 0.3 * c["m0"], "kg", ("lb",), sig=3),
        ),
        phrasings=(
            "A propeller aircraft has a propulsive efficiency of {eta}, a brake-specific fuel consumption of {bsfc} and a cruise lift-to-drag ratio of {LD}. It begins cruise at {m0} and burns {mf} of fuel. Using the Breguet range equation for propeller aircraft, what is the range?",
            "Estimate the cruise range of a turboprop with BSFC = {bsfc}, propeller efficiency {eta}, L/D = {LD}, initial cruise mass {m0} and cruise fuel {mf}. Use the propeller form of the Breguet equation.",
            "Using R = (eta / (BSFC * g)) * (L/D) * ln(W_initial / W_final), find the range of a piston aircraft with eta = {eta}, BSFC = {bsfc}, L/D = {LD}, starting mass {m0} and fuel burned {mf}.",
        ),
        answer_name="range",
        answer_units=("km", "nmi"),
        solve=lambda q: q.eta / (q.bsfc * G0) * q.LD * ln(q.m0 / (q.m0 - q.mf)),
        valid=_fuel_ok,
    ),
    Template(
        id="jet_endurance",
        family="performance",
        difficulty=2,
        params=(TSFC, LD_JET, M0_JET, FUEL_JET),
        phrasings=(
            "A jet aircraft loiters at its best lift-to-drag ratio of {LD}. TSFC is {c}. It starts the loiter at {m0} and may burn {mf} of fuel. What is the maximum endurance?",
            "Compute the Breguet endurance of a jet with L/D = {LD}, TSFC = {c}, initial mass {m0} and fuel available {mf}.",
            "How long can a jet loiter with {mf} of fuel if it starts at {m0}, holds L/D = {LD} and its engines have a TSFC of {c}? Use the Breguet endurance equation.",
        ),
        answer_name="endurance",
        answer_units=("h", "min"),
        solve=lambda q: 1 / (q.c * G0) * q.LD * ln(q.m0 / (q.m0 - q.mf)),
        valid=_fuel_ok,
    ),
    Template(
        id="level_turn_radius",
        family="performance",
        difficulty=2,
        params=(SPEED_FAST, BANK),
        phrasings=(
            "An aircraft performs a coordinated level turn at a true airspeed of {V} with a bank angle of {phi}. What is the turn radius?",
            "Find the radius of a steady, level, coordinated turn flown at {V} TAS and {phi} of bank.",
            "A pilot banks to {phi} at a true airspeed of {V} and holds altitude. Compute the radius of the turn.",
        ),
        answer_name="turn radius",
        answer_units=("m", "ft", "km"),
        solve=lambda q: q.V**2 / (G0 * tan(q.phi)),
    ),
    Template(
        id="level_turn_rate",
        family="performance",
        difficulty=2,
        params=(SPEED_FAST, BANK),
        phrasings=(
            "An aircraft performs a coordinated level turn at a true airspeed of {V} with a bank angle of {phi}. What is its rate of turn?",
            "Compute the turn rate of a steady, level, coordinated turn at {V} TAS and {phi} bank.",
            "At {V} true airspeed and a bank angle of {phi} in level flight, how fast does the heading change?",
        ),
        answer_name="turn rate",
        answer_units=("deg/s", "rad/s"),
        solve=lambda q: G0 * tan(q.phi) / q.V,
    ),
    Template(
        id="rate_of_climb",
        family="performance",
        difficulty=2,
        params=(
            MASS,
            Param("V", 40, 150, "m/s", ("kt",), sig=3),
            Param("D", lambda c: c["m"] * G / 18 / 1000, lambda c: c["m"] * G / 8 / 1000, "kN", ("lbf",), sig=3),
            Param("T", lambda c: 1.15 * c["D"], lambda c: 2.5 * c["D"], "kN", ("lbf",), sig=3),
        ),
        phrasings=(
            "An aircraft of mass {m} climbs steadily at a true airspeed of {V}. Its engines deliver {T} of thrust and the drag is {D}. Using the small-angle approximation, what is the rate of climb?",
            "Estimate the steady rate of climb of a {m} airplane flying at {V} TAS with thrust {T} and drag {D}. Assume a shallow climb angle.",
            "Thrust {T}, drag {D}, true airspeed {V}, mass {m}. What is the rate of climb, using RC = (T - D) V / W?",
        ),
        answer_name="rate of climb",
        answer_units=("m/s", "ft/min"),
        solve=lambda q: (q.T - q.D) * q.V / (q.m * G0),
        valid=lambda q: (q.T / q.D).m_as("dimensionless") > 1.05,
    ),
    Template(
        id="glide_range",
        family="performance",
        difficulty=1,
        params=(
            Param("h", 500, 12_000, "m", ("ft",), sig=3),
            Param("LD", 8, 45, "dimensionless", sig=2),
        ),
        phrasings=(
            "An aircraft with a best glide ratio (L/D) of {LD} loses all engine power at a height of {h} above flat terrain. In still air, how far can it glide?",
            "A glider with L/D = {LD} starts from {h} above ground. What is its still-air glide distance?",
            "Compute the maximum still-air glide distance from a height of {h} for a lift-to-drag ratio of {LD}.",
        ),
        answer_name="glide distance",
        answer_units=("km", "nmi"),
        solve=lambda q: q.h * q.LD,
    ),
]

