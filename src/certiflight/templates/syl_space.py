"""Space dynamics topics of the GATE 2026 Aerospace syllabus: two-body orbits, period, Kepler's laws, escape velocity."""

from __future__ import annotations

import math

from ..physics import sqrt
from ..units import Q_
from .worked import P, make

F = "space_dynamics"
MU, RE = Q_(398600.0, "km**3/s**2"), Q_(6378.0, "km")
EARTH = "For Earth use mu = 398600 km³/s² and a radius of 6378 km."
EARTH_CODE = "mu = 398600e9  # m^3/s^2\nRe = 6378e3  # m\n"
ALT = ("nmi",)

HP = P("hp", "perigee altitude", 180, 2000, "km", ALT)
HA = P("ha", "apogee altitude", lambda c: c["hp"] + 200, 36_000, "km", ALT, log=True)


def n(x) -> float:
    return x.m_as("dimensionless")


TEMPLATES = [
    make("circular_orbit_speed", F, 1, f"Find the speed of a satellite in a circular Earth orbit. {EARTH}",
         [P("h", "orbit altitude", 180, 36_000, "km", ALT, log=True)],
         [f"A satellite moves on a circular orbit {{h}} above the Earth's surface. What is its orbital speed? {EARTH}",
          f"How fast must a spacecraft fly to stay in a circular orbit at an altitude of {{h}}? {EARTH}"],
         "orbital speed", ("km/s", "m/s"), lambda q: sqrt(MU / (RE + q.h)),
         "gravity is the centripetal force: v = sqrt(mu / r) with r = Re + h.", EARTH_CODE + "ans = sqrt(mu / (Re + h))"),
    make("orbital_period", F, 2, f"Find the period of an elliptical Earth orbit. {EARTH}", [HP, HA],
         [f"A satellite has a perigee altitude of {{hp}} and an apogee altitude of {{ha}}. How long does one orbit take? {EARTH}",
          f"Using Kepler's third law, find the period of an Earth orbit with perigee {{hp}} and apogee {{ha}} above the surface. {EARTH}"],
         "orbital period", ("min", "h"), lambda q: 2 * math.pi * sqrt((RE + (q.hp + q.ha) / 2) ** 3 / MU),
         "the semi-major axis is the mean of the perigee and apogee radii; T = 2 pi sqrt(a^3 / mu).",
         EARTH_CODE + "a = ((Re + hp) + (Re + ha)) / 2\nans = 2 * pi * sqrt(a ** 3 / mu)"),
    make("escape_speed", F, 1, "Find the escape speed from the surface of a planet without atmosphere.",
         [P("mu", "gravitational parameter", 5000, 400_000, "km**3/s**2", log=True), P("Rp", "planet radius", 1500, 8000, "km")],
         ["A planet has a radius of {Rp} and a gravitational parameter GM of {mu}. What is the escape speed from its surface?",
          "What speed must a probe have at the surface of an airless body (radius {Rp}, mu = {mu}) to leave it for good?"],
         "escape speed", ("km/s", "m/s"), lambda q: sqrt(2 * q.mu / q.Rp),
         "the total energy must be zero: v = sqrt(2 mu / r).", "ans = sqrt(2 * mu / Rp)"),
    make("perigee_speed", F, 2, f"Find the speed of a satellite at the perigee of its Earth orbit. {EARTH}", [HP, HA],
         [f"An Earth satellite moves between {{hp}} (perigee altitude) and {{ha}} (apogee altitude). What is its speed at perigee? {EARTH}",
          f"Find the perigee speed on an elliptical orbit with perigee altitude {{hp}} and apogee altitude {{ha}}. {EARTH}"],
         "perigee speed", ("km/s", "m/s"), lambda q: sqrt(MU * (2 / (RE + q.hp) - 1 / (RE + (q.hp + q.ha) / 2))),
         "vis-viva equation v^2 = mu (2 / r - 1 / a) at the perigee radius, with a the mean of both radii.",
         EARTH_CODE + "rp, ra = Re + hp, Re + ha\na = (rp + ra) / 2\nans = sqrt(mu * (2 / rp - 1 / a))"),
    make("orbit_eccentricity", F, 1, "Find the eccentricity of an elliptical Earth orbit. The Earth's radius is 6378 km.", [HP, HA],
         ["An Earth orbit has its perigee at an altitude of {hp} and its apogee at {ha}. With an Earth radius of 6378 km, what is the eccentricity?",
          "Compute the eccentricity of a satellite orbit whose altitude varies between {hp} and {ha} (Earth radius 6378 km)."],
         "eccentricity", ("dimensionless",), lambda q: (q.ha - q.hp) / (2 * RE + q.ha + q.hp),
         "e = (ra - rp) / (ra + rp) with radii measured from the Earth's centre.",
         "Re = 6378e3  # m\nrp, ra = Re + hp, Re + ha\nans = (ra - rp) / (ra + rp)"),
    make("semi_major_axis_from_state", F, 2, "Find the semi-major axis of an Earth orbit from one position and speed. Use mu = 398600 km³/s².",
         [P("r", "distance from the Earth's centre", 6700, 40_000, "km", log=True),
          P("v", "speed", lambda c: 0.75 * math.sqrt(398600 / c["r"]), lambda c: 1.3 * math.sqrt(398600 / c["r"]), "km/s", ("m/s",), sig=4)],
         ["At a distance of {r} from the Earth's centre a satellite has a speed of {v}. What is the semi-major axis of its orbit? Take mu = 398600 km³/s².",
          "Tracking gives a radius of {r} (from the Earth's centre) and an orbital speed of {v}. With mu = 398600 km³/s², find the semi-major axis."],
         "semi-major axis", ("km",), lambda q: 1 / (2 / q.r - q.v**2 / MU),
         "vis-viva equation solved for a: 1 / a = 2 / r - v^2 / mu.", "mu = 398600e9  # m^3/s^2\nans = 1 / (2 / r - v ** 2 / mu)"),
    make("altitude_from_period", F, 2, f"Find the altitude of a circular Earth orbit from its period. {EARTH}",
         [P("Tp", "orbital period", 90, 1500, "min", ("h",), log=True)],
         [f"A satellite on a circular Earth orbit needs {{Tp}} per revolution. At what altitude does it fly? {EARTH}",
          f"Which altitude gives a circular Earth orbit a period of {{Tp}}? {EARTH}"],
         "altitude", ("km", "nmi"), lambda q: (MU * (q.Tp / (2 * math.pi)) ** 2) ** (1 / 3) - RE,
         "Kepler's third law gives r = (mu (T / 2 pi)^2)^(1/3); subtract the Earth's radius.",
         EARTH_CODE + "ans = (mu * (Tp / (2 * pi)) ** 2) ** (1 / 3) - Re", valid=lambda q: q.Tp.m_as("min") > 91),
    make("hyperbolic_excess_speed", F, 2, f"Find the speed a probe keeps far away from the Earth (hyperbolic excess speed). {EARTH}",
         [P("h", "burnout altitude", 180, 2000, "km", ALT), P("v", "burnout speed", 11.3, 16, "km/s", ("m/s",))],
         [f"A probe leaves the Earth with a speed of {{v}} at an altitude of {{h}}. What speed is left when it is very far from the Earth? {EARTH}",
          f"Burnout at {{h}} altitude and {{v}}. Find the hyperbolic excess speed. {EARTH}"],
         "hyperbolic excess speed", ("km/s", "m/s"), lambda q: sqrt(q.v**2 - 2 * MU / (RE + q.h)),
         "energy is conserved: v_inf^2 = v^2 - 2 mu / r.", EARTH_CODE + "ans = sqrt(v ** 2 - 2 * mu / (Re + h))"),
    make("apogee_speed_from_perigee", F, 1, "Find the apogee speed of a satellite from Kepler's second law.",
         [P("rp", "perigee radius from the Earth's centre", 6600, 9000, "km"), P("ra", "apogee radius from the Earth's centre", lambda c: 1.1 * c["rp"], 45_000, "km", log=True),
          P("vp", "perigee speed", lambda c: math.sqrt(398600 * 2 * c["ra"] / (c["rp"] * (c["rp"] + c["ra"]))), lambda c: math.sqrt(398600 * 2 * c["ra"] / (c["rp"] * (c["rp"] + c["ra"]))), "km/s", ("m/s",), sig=4)],
         ["A satellite passes its perigee, {rp} from the Earth's centre, at {vp}. What is its speed at apogee, {ra} from the centre?",
          "The perigee and apogee radii of an orbit are {rp} and {ra}. The perigee speed is {vp}. Use the conservation of angular momentum to find the apogee speed."],
         "apogee speed", ("km/s", "m/s"), lambda q: q.vp * q.rp / q.ra,
         "at perigee and apogee the velocity is perpendicular to the radius, so rp vp = ra va.", "ans = vp * rp / ra", keep=("rp", "ra", "vp")),  # with the known mu of the Earth any two give the third
    make("surface_gravity_at_altitude", F, 1, "Find the gravitational acceleration at an altitude above a planet.",
         [P("gs", "gravity at the surface", 1.5, 25, "m/s**2"), P("Rp", "planet radius", 1700, 9000, "km"), P("h", "altitude", 200, 8000, "km", log=True)],
         ["The gravitational acceleration at the surface of a planet of radius {Rp} is {gs}. What is it at an altitude of {h}?",
          "A planet has radius {Rp} and surface gravity {gs}. Find the acceleration due to gravity {h} above the surface."],
         "gravitational acceleration", ("m/s**2",), lambda q: q.gs * (q.Rp / (q.Rp + q.h)) ** 2,
         "gravity falls with the square of the distance from the centre: g = gs (R / (R + h))^2.", "ans = gs * (Rp / (Rp + h)) ** 2"),
]
