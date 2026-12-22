from __future__ import annotations

import math

from ..physics import ln
from ..units import G0
from .base import Param, Template

ISP = Param("Isp", 200, 460, "s", sig=3)
M0_ROCKET = Param("m0", 500, 500_000, "kg", ("lb",), sig=3, log=True)

TEMPLATES = [
    Template(
        id="rocket_delta_v",
        family="propulsion",
        difficulty=1,
        params=(
            ISP,
            M0_ROCKET,
            Param("mp", lambda c: 0.3 * c["m0"], lambda c: 0.92 * c["m0"], "kg", ("lb",), sig=3),
        ),
        phrasings=(
            "A rocket stage has a specific impulse of {Isp}, an initial mass of {m0} and burns {mp} of propellant. Ignoring gravity and drag losses, what delta-v does it deliver?",
            "Using the Tsiolkovsky rocket equation, compute the ideal delta-v of a stage with Isp = {Isp}, liftoff mass {m0} and propellant mass {mp}.",
            "An upper stage starts at {m0}, of which {mp} is propellant. The engine's specific impulse is {Isp}. Find the ideal velocity change.",
        ),
        answer_name="delta-v",
        answer_units=("m/s", "km/s", "ft/s"),
        solve=lambda q: q.Isp * G0 * ln(q.m0 / (q.m0 - q.mp)),
        valid=lambda q: (q.mp / q.m0).m_as("dimensionless") < 0.95,
    ),
    Template(
        id="propellant_for_delta_v",
        family="propulsion",
        difficulty=2,
        params=(
            ISP,
            M0_ROCKET,
            Param("dv", 300, 9000, "m/s", ("ft/s", "km/s"), sig=3),
        ),
        phrasings=(
            "A spacecraft with an initial mass of {m0} must perform a {dv} manoeuvre using an engine with a specific impulse of {Isp}. How much propellant does it burn (ideal rocket equation)?",
            "Using the Tsiolkovsky rocket equation, find the propellant mass needed for a delta-v of {dv} if the vehicle starts at {m0} and the engine Isp is {Isp}.",
            "Initial mass {m0}, Isp {Isp}, required delta-v {dv}. Compute the propellant mass consumed.",
        ),
        answer_name="propellant mass",
        answer_units=("kg", "lb"),
        solve=lambda q: q.m0 * (1 - math.exp(-(q.dv / (q.Isp * G0)).m_as("dimensionless"))),
        valid=lambda q: (q.dv / (q.Isp * G0)).m_as("dimensionless") < math.log(1 / 0.08),
    ),
]
