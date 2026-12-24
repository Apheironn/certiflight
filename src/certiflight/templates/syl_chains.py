"""Questions that join two or three of the syllabus skills. Every single skill is trained on its own.

CHAINS_TRAIN are trained; CHAINS_VAL guide choices (`val_hard`); CHAINS_TEST are used only in the final test (`test_new_chain`).
"""

from __future__ import annotations

import math

from .. import gasdynamics as gd
from ..physics import R_AIR, isa_density, isa_pressure, isa_speed_of_sound, isa_temperature, sqrt
from ..units import G0, Q_
from .syl_flight import ISA_CODE
from .syl_propulsion import CP
from .syl_space import ALT, EARTH, EARTH_CODE, MU, RE
from .syl_structures import YOUNG, hz
from .worked import P, make

SPD = ("kt", "ft/s")
AIR = "Use gamma = 1.4 for air."
RAIR = Q_(R_AIR, "J/(kg*K)")
H = P("h", "geopotential altitude", 1000, 18_000, "m", ("ft",))


def n(x) -> float:
    return x.m_as("dimensionless")


def rad(x) -> float:
    return x.m_as("rad")


def _delta_v(m0, m1, isp):
    return isp * G0 * math.log(n(m0 / m1))


CHAINS_TRAIN = [
    make("speed_behind_normal_shock", "gas_dynamics", 3, f"Find the flow speed behind a normal shock in air. {AIR} R = 287 J/(kg·K).",
         [P("T1", "static temperature in front of the shock", 200, 340, "K"), P("M1", "Mach number in front of the shock", 1.2, 4)],
         [f"Air with a static temperature of {{T1}} meets a normal shock at Mach {{M1}}. At what speed does it leave the shock? {AIR} R = 287 J/(kg·K).", f"A normal shock stands in a Mach {{M1}} air stream; the static temperature upstream is {{T1}}. Find the velocity downstream. {AIR} R = 287 J/(kg·K)."],
         "flow speed", ("m/s", "ft/s"), lambda q: gd.shock_m2(n(q.M1)) * sqrt(1.4 * Q_(287, "J/(kg*K)") * q.T1 * gd.shock_t(n(q.M1))),
         "speed in front V1 = M1 sqrt(gamma R T1); continuity across the shock gives V2 = V1 / (rho2 / rho1).", "V1 = M1 * sqrt(1.4 * 287 * T1)\nrho_ratio = 2.4 * M1 ** 2 / (0.4 * M1 ** 2 + 2)\nans = V1 / rho_ratio"),
    make("true_airspeed_from_pitot_at_altitude", "flight_mechanics", 3, "Find the true airspeed from a pitot-static measurement at an altitude in the International Standard Atmosphere. Treat the flow as incompressible.",
         [P("dp", "difference between total and static pressure", 0.4, 6, "kPa", ("psi",), log=True), P("h", "geopotential altitude", 300, 9000, "m", ("ft",))],
         ["At {h} on a standard day the pitot-static system of a slow aircraft measures a pressure difference of {dp}. What is its true airspeed in incompressible flow?", "Pitot-static pressure difference {dp}, ISA altitude {h}, incompressible flow. Find the true airspeed."],
         "true airspeed", ("m/s", "kt"), lambda q: sqrt(2 * q.dp / isa_density(q.h)), "ISA density at the altitude, then V = sqrt(2 dp / rho).", ISA_CODE + "ans = sqrt(2 * dp / rho)", valid=lambda q: sqrt(2 * q.dp / isa_density(q.h)).m_as("m/s") < 130),
    make("stagnation_temperature_at_altitude", "gas_dynamics", 2, f"Find the stagnation temperature at the nose of an aircraft in the International Standard Atmosphere. {AIR}", [H, P("M", "Mach number", 0.4, 3.2)],
         [f"An aircraft flies at Mach {{M}} at {{h}} in the standard atmosphere. What is the stagnation temperature of the air? {AIR}", f"Find the total temperature at an engine intake: Mach {{M}}, ISA altitude {{h}}. {AIR}"],
         "stagnation temperature", ("K",), lambda q: isa_temperature(q.h) * gd.t_ratio(n(q.M)), "ISA temperature at the altitude, then Tt = T (1 + 0.2 M^2).", ISA_CODE + "ans = T * (1 + 0.2 * M ** 2)"),
    make("apogee_from_perigee_speed", "space_dynamics", 3, f"Find the apogee altitude of an Earth orbit from the speed at perigee. {EARTH}",
         [P("hp", "perigee altitude", 180, 1500, "km", ALT), P("vp", "perigee speed", lambda c: 1.04 * math.sqrt(398600 / (6378 + c["hp"])), lambda c: 1.3 * math.sqrt(398600 / (6378 + c["hp"])), "km/s", ("m/s",), sig=4)],
         [f"A launcher releases a satellite at an altitude of {{hp}} with a horizontal speed of {{vp}}, more than the circular speed. How high is the apogee? {EARTH}", f"Perigee altitude {{hp}}, perigee speed {{vp}}: find the apogee altitude of this Earth orbit. {EARTH}"],
         "apogee altitude", ("km", "nmi"), lambda q: 2 / (2 / (RE + q.hp) - q.vp**2 / MU) - (RE + q.hp) - RE, "vis-viva gives the semi-major axis from r and v at perigee; ra = 2 a - rp; subtract the Earth's radius.",
         EARTH_CODE + "rp = Re + hp\na = 1 / (2 / rp - vp ** 2 / mu)\nra = 2 * a - rp\nans = ra - Re"),
    make("shaft_stress_from_power", "strength_of_materials", 2, "Find the maximum shear stress in a solid round shaft that transmits a given power.",
         [P("Pw", "power", 5, 2500, "kW", ("hp",), log=True), P("N", "rotation speed", 300, 12_000, "rpm", log=True), P("d", "shaft diameter", 15, 150, "mm", ("inch",))],
         ["A solid shaft with a diameter of {d} transmits {Pw} at {N}. What is the maximum shear stress in it?", "Power {Pw}, speed {N}, solid round shaft of diameter {d}. Find the peak torsional shear stress."],
         "maximum shear stress", ("MPa", "ksi"), lambda q: 16 * q.Pw / (q.N.to("rad/s").m * Q_(1, "1/s")) / (math.pi * q.d**3), "torque T = P / omega with omega = 2 pi N / 60, then tau = 16 T / (pi d^3).", "Tq = Pw / N\nans = 16 * Tq / (pi * d ** 3)",
         valid=lambda q: 3 < (16 * q.Pw / (q.N.to("rad/s").m * Q_(1, "1/s")) / (math.pi * q.d**3)).m_as("MPa") < 400),
    make("tip_mass_frequency", "vibration", 3, "Find the natural frequency, in cycles per second, of a mass at the tip of a massless cantilever with a solid rectangular section.",
         [YOUNG, P("b", "section width", 10, 120, "mm", ("inch",), sig=2), P("hb", "section depth in the direction of motion", 4, 80, "mm", ("inch",), sig=2), P("L", "length", 0.2, 2.5, "m", ("ft",), sig=2), P("m", "tip mass", 0.5, 200, "kg", ("lb",), log=True)],
         ["A store of {m} is fixed to the tip of a light cantilever beam of length {L}. The section is rectangular, {b} wide and {hb} deep in the direction of motion, with E = {E}. What is the natural frequency in cycles per second, neglecting the beam's mass?", "Massless cantilever, length {L}, section {b} x {hb} (the second value is in the direction of motion), modulus {E}, tip mass {m}. Find the bending natural frequency in Hz."],
         "natural frequency", ("Hz",), lambda q: hz(sqrt(3 * q.E * (q.b * q.hb**3 / 12) / q.L**3 / q.m)), "I = b h^3 / 12, tip stiffness k = 3 E I / L^3, f = sqrt(k / m) / (2 pi).", "I = b * hb ** 3 / 12\nk = 3 * E * I / L ** 3\nans = sqrt(k / m) / (2 * pi)",
         valid=lambda q: 0.3 < hz(sqrt(3 * q.E * (q.b * q.hb**3 / 12) / q.L**3 / q.m)).m < 300),
    make("compressor_power_from_pressure_ratio", "engines", 3, "Find the power that drives an air compressor. Use cp = 1005 J/(kg·K) and gamma = 1.4.",
         [P("mdot", "air mass flow", 2, 400, "kg/s", ("lb/s",), log=True), P("T1", "inlet stagnation temperature", 220, 320, "K"), P("rp", "pressure ratio", 2, 40), P("eta", "isentropic efficiency", 0.75, 0.92, sig=2)],
         ["A compressor with a pressure ratio of {rp} and an isentropic efficiency of {eta} takes in {mdot} of air at a stagnation temperature of {T1}. What power does it need? cp = 1005 J/(kg·K), gamma = 1.4.", "Air flow {mdot}, inlet total temperature {T1}, pressure ratio {rp}, isentropic efficiency {eta}; cp = 1005 J/(kg·K), gamma = 1.4. Find the compressor power."],
         "compressor power", ("MW", "hp"), lambda q: q.mdot * CP * q.T1 * (n(q.rp) ** (1 / 3.5) - 1) / n(q.eta), "ideal temperature rise from the pressure ratio, divided by the efficiency, times mdot cp.", "rise = T1 * (rp ** (0.4 / 1.4) - 1) / eta\nans = mdot * 1005 * rise"),
    make("induced_drag_force", "fluid_mechanics", 3, "Find the induced drag of an airplane in steady level flight.",
         [P("m", "aircraft mass", 800, 250_000, "kg", ("lb",), log=True), P("b", "wing span", lambda c: 0.95 * c["m"] ** 0.33, lambda c: 1.25 * c["m"] ** 0.33, "m", ("ft",)), P("rho", "air density", 0.4, 1.225, "kg/m**3", ("slug/ft**3",)),
          P("V", "true airspeed", 60, 260, "m/s", SPD), P("e", "span efficiency factor", 0.75, 0.95, sig=2)],
         ["An airplane of mass {m} with a wing span of {b} and a span efficiency factor of {e} flies level at {V} in air of density {rho}. What is its induced drag?", "Level flight: mass {m}, span {b}, e = {e}, true airspeed {V}, air density {rho}. Find the induced drag force."],
         "induced drag", ("kN", "lbf"), lambda q: (q.m * G0) ** 2 / (0.5 * q.rho * q.V**2 * math.pi * q.b**2 * q.e), "lift equals weight; with CDi = CL^2 / (pi e AR) the wing area cancels: Di = W^2 / (q pi b^2 e).", "W = m * g0\nq = 0.5 * rho * V ** 2\nans = W ** 2 / (q * pi * b ** 2 * e)"),
    make("thrust_from_chamber_and_specific_impulse", "rockets", 2, "Find the propellant mass flow of a rocket engine from its nozzle data and specific impulse.",
         [P("CF", "thrust coefficient", 1.2, 1.9), P("pc", "chamber pressure", 1.5, 20, "MPa", ("psi",)), P("dt", "throat diameter", 20, 400, "mm", ("inch",), log=True), P("Isp", "specific impulse", 210, 450, "s")],
         ["A rocket engine has a throat diameter of {dt}, a chamber pressure of {pc}, a thrust coefficient of {CF} and a specific impulse of {Isp}. How much propellant does it burn per unit time?", "Find the propellant mass flow: C_F = {CF}, pc = {pc}, throat diameter {dt}, Isp = {Isp}."],
         "propellant mass flow", ("kg/s", "lb/s"), lambda q: q.CF * q.pc * math.pi * q.dt**2 / 4 / (q.Isp * G0), "thrust F = CF pc At, then mdot = F / (Isp g0).", "F = CF * pc * pi * dt ** 2 / 4\nans = F / (Isp * g0)"),
    make("two_stage_delta_v", "rockets", 3, "Find the total ideal delta-v of a two-stage rocket. The empty first stage is dropped before the second stage fires.",
         [P("mp1", "propellant of the first stage", 5000, 400_000, "kg", ("lb",), log=True), P("ms1", "structure of the first stage", lambda c: 0.06 * c["mp1"], lambda c: 0.14 * c["mp1"], "kg", ("lb",)), P("mp2", "propellant of the second stage", lambda c: 0.12 * c["mp1"], lambda c: 0.35 * c["mp1"], "kg", ("lb",)),
          P("ms2", "structure of the second stage", lambda c: 0.08 * c["mp2"], lambda c: 0.16 * c["mp2"], "kg", ("lb",)), P("mpl", "payload mass", lambda c: 0.08 * c["mp2"], lambda c: 0.4 * c["mp2"], "kg", ("lb",)), P("Isp1", "specific impulse of the first stage", 230, 340, "s"), P("Isp2", "specific impulse of the second stage", 290, 460, "s")],
         ["A two-stage rocket carries a payload of {mpl}. First stage: {mp1} of propellant, {ms1} of structure, Isp {Isp1}. Second stage: {mp2} of propellant, {ms2} of structure, Isp {Isp2}. The empty first stage is dropped before the second one fires. What is the total ideal delta-v?",
          "Stage 1 has {mp1} propellant and {ms1} structure (Isp = {Isp1}); stage 2 has {mp2} propellant and {ms2} structure (Isp = {Isp2}); payload {mpl}. The first stage is jettisoned when empty. Find the ideal velocity gain of the whole rocket."],
         "total delta-v", ("m/s", "km/s", "ft/s"), lambda q: _delta_v(q.mp1 + q.ms1 + q.mp2 + q.ms2 + q.mpl, q.ms1 + q.mp2 + q.ms2 + q.mpl, q.Isp1) + _delta_v(q.mp2 + q.ms2 + q.mpl, q.ms2 + q.mpl, q.Isp2),
         "apply the rocket equation to each burn; the second stage with payload is the load of the first; add both.",
         "upper = mp2 + ms2 + mpl\ndv1 = Isp1 * g0 * log((mp1 + ms1 + upper) / (ms1 + upper))\ndv2 = Isp2 * g0 * log(upper / (ms2 + mpl))\nans = dv1 + dv2"),
    make("expansion_fan_pressure", "gas_dynamics", 3, f"Find the static pressure behind a Prandtl-Meyer expansion in air. {AIR}",
         [P("p1", "static pressure in front of the corner", 10, 150, "kPa", ("psi",), log=True), P("M1", "Mach number in front of the corner", 1.2, 3), P("th", "turning angle", 4, 25, "deg", sig=2)],
         [f"Air at Mach {{M1}} and a static pressure of {{p1}} expands around a convex corner of {{th}}. What is the static pressure after the corner? {AIR}", f"Centred expansion fan in air: M1 = {{M1}}, p1 = {{p1}}, turning angle {{th}}. Find p2. {AIR}"],
         "static pressure", ("kPa", "psi"), lambda q: q.p1 * gd.p_ratio(n(q.M1)) / gd.p_ratio(gd.solve(gd.prandtl_meyer, gd.prandtl_meyer(n(q.M1)) + rad(q.th), 1.0, 20.0)),
         "nu(M2) = nu(M1) + theta gives M2 (bisection); the flow is isentropic, so p2 / p1 follows from (1 + 0.2 M^2)^3.5.",
         "def nu(M):\n    return sqrt(6) * atan(sqrt((M ** 2 - 1) / 6)) - atan(sqrt(M ** 2 - 1))\n\ntarget = nu(M1) + th\nlo, hi = 1.0, 30.0\nfor _ in range(100):\n    mid = (lo + hi) / 2\n    if nu(mid) < target:\n        lo = mid\n    else:\n        hi = mid\nM2 = lo\nans = p1 * ((1 + 0.2 * M1 ** 2) / (1 + 0.2 * M2 ** 2)) ** 3.5"),
    make("nozzle_exit_mach_and_speed", "gas_dynamics", 3, f"Find the speed of air at the exit of an isentropic nozzle from its reservoir state and the exit pressure. {AIR} R = 287 J/(kg·K).",
         [P("pt", "reservoir pressure", 150, 3000, "kPa", ("psi",), log=True), P("Tt", "reservoir temperature", 280, 1500, "K"), P("pe", "exit static pressure", lambda c: 0.02 * c["pt"], lambda c: 0.8 * c["pt"], "kPa", ("psi",), log=True)],
         [f"Air expands isentropically from a reservoir at {{pt}} and {{Tt}} to an exit pressure of {{pe}}. How fast does it leave the nozzle? {AIR} R = 287 J/(kg·K).", f"Reservoir {{pt}}, {{Tt}}; nozzle exit at {{pe}}; isentropic air flow. Find the exit velocity. {AIR} R = 287 J/(kg·K)."],
         "exit speed", ("m/s", "ft/s"), lambda q: sqrt(7 * Q_(287, "J/(kg*K)") * q.Tt * (1 - n(q.pe / q.pt) ** (1 / 3.5))), "exit temperature from the isentropic relation, then the energy equation with cp = 3.5 R.", "Te = Tt * (pe / pt) ** (0.4 / 1.4)\ncp = 3.5 * 287\nans = sqrt(2 * cp * (Tt - Te))"),
]

CHAINS_VAL = [
    make("half_orbit_transfer_time", "space_dynamics", 3, f"Find how long a spacecraft coasts from perigee to apogee of an elliptical Earth orbit. {EARTH}",
         [P("hp", "perigee altitude", 180, 2000, "km", ALT), P("ha", "apogee altitude", lambda c: c["hp"] + 500, 36_000, "km", ALT, log=True)],
         [f"A spacecraft coasts on an ellipse from a perigee altitude of {{hp}} up to an apogee altitude of {{ha}}. How long does this take? {EARTH}", f"Time from perigee to apogee: perigee {{hp}}, apogee {{ha}} above the Earth. {EARTH}"],
         "coast time", ("min", "h"), lambda q: math.pi * sqrt((RE + (q.hp + q.ha) / 2) ** 3 / MU), "it is half the orbital period, pi sqrt(a^3 / mu), with a the mean of both radii.", EARTH_CODE + "a = Re + (hp + ha) / 2\nans = pi * sqrt(a ** 3 / mu)"),
    make("oblique_shock_exit_mach", "gas_dynamics", 3, f"Find the Mach number behind an oblique shock in air. {AIR}", [P("M1", "Mach number in front of the shock", 1.7, 4.2), P("beta", "shock wave angle", 26, 60, "deg")],
         [f"A Mach {{M1}} air flow passes an oblique shock with a wave angle of {{beta}}. What is the Mach number behind the shock? {AIR}", f"Oblique shock in air: M1 = {{M1}}, beta = {{beta}}. Find M2. {AIR}"],
         "Mach number", ("dimensionless",), lambda q: Q_(gd.shock_m2(n(q.M1) * math.sin(rad(q.beta))) / math.sin(rad(q.beta) - gd.deflection(n(q.M1), rad(q.beta))), "dimensionless"),
         "normal component Mn1 = M1 sin(beta), Mn2 from the normal shock, deflection theta from the theta-beta-M relation, M2 = Mn2 / sin(beta - theta).",
         "Mn1 = M1 * sin(beta)\nMn2 = sqrt((1 + 0.2 * Mn1 ** 2) / (1.4 * Mn1 ** 2 - 0.2))\ntheta = atan(2 / tan(beta) * (Mn1 ** 2 - 1) / (M1 ** 2 * (1.4 + cos(2 * beta)) + 2))\nans = Mn2 / sin(beta - theta)", valid=lambda q: n(q.M1) * math.sin(rad(q.beta)) > 1.1),
    make("turbojet_thrust_at_altitude", "engines", 3, "Find the net thrust of a turbojet at a flight Mach number in the International Standard Atmosphere. The exhaust is fully expanded and the fuel mass is neglected.",
         [P("mdot", "air mass flow", 5, 300, "kg/s", ("lb/s",), log=True), P("h", "geopotential altitude", 1000, 14_000, "m", ("ft",)), P("M", "flight Mach number", 0.4, 0.95, sig=2), P("Ve", "exhaust speed", 420, 950, "m/s", SPD)],
         ["A turbojet flies at Mach {M} at {h} (ISA). It swallows {mdot} of air and ejects it at {Ve}, fully expanded. What is its net thrust without the fuel mass?", "Net thrust of a jet engine: ISA altitude {h}, Mach {M}, air flow {mdot}, jet speed {Ve}, exit pressure ambient, fuel mass neglected."],
         "net thrust", ("kN", "lbf"), lambda q: q.mdot * (q.Ve - n(q.M) * isa_speed_of_sound(q.h)), "flight speed V0 = M sqrt(gamma R T) with the ISA temperature, then F = mdot (Ve - V0).", ISA_CODE + "V0 = M * sqrt(gamma * R * T)\nans = mdot * (Ve - V0)"),
    make("shaft_twist_from_power", "strength_of_materials", 3, "Find the angle of twist of a solid round shaft that transmits a given power.",
         [P("Pw", "power", 5, 1500, "kW", ("hp",), log=True), P("N", "rotation speed", 300, 9000, "rpm", log=True), P("L", "shaft length", 0.4, 4, "m", ("ft",), sig=2), P("d", "shaft diameter", 20, 120, "mm", ("inch",)), P("G", "shear modulus", 25, 82, "GPa", ("ksi",))],
         ["A solid shaft, {L} long and {d} in diameter, transmits {Pw} at {N}. G = {G}. By what angle does it twist?", "Drive shaft: power {Pw}, speed {N}, length {L}, diameter {d}, shear modulus {G}. Find the twist angle between its ends."],
         "angle of twist", ("deg",), lambda q: Q_(n(q.Pw / (q.N.to("rad/s").m * Q_(1, "1/s")) * q.L * 32 / (q.G * math.pi * q.d**4)), "rad"), "torque T = P / omega, polar moment J = pi d^4 / 32, phi = T L / (G J).", "Tq = Pw / N\nJ = pi * d ** 4 / 32\nans = Tq * L / (G * J)",
         valid=lambda q: 0.03 < math.degrees(n(q.Pw / (q.N.to("rad/s").m * Q_(1, "1/s")) * q.L * 32 / (q.G * math.pi * q.d**4))) < 15),
    make("fuel_air_ratio_from_pressure_ratio", "engines", 3, "Find the fuel-air ratio of a gas turbine from its compressor pressure ratio and turbine inlet temperature. The compressor is isentropic. Neglect the fuel mass in the energy balance; cp = 1005 J/(kg·K), gamma = 1.4.",
         [P("T2", "compressor inlet stagnation temperature", 220, 320, "K"), P("rp", "compressor pressure ratio", 5, 35), P("T4", "turbine inlet stagnation temperature", 1200, 1900, "K"), P("Qr", "heating value of the fuel", 40, 48, "MJ/kg")],
         ["A gas turbine takes in air at {T2} (stagnation). The isentropic compressor has a pressure ratio of {rp}, and the turbine inlet temperature is {T4}. The fuel has a heating value of {Qr} and burns completely. What is the fuel-air ratio? Neglect the fuel mass in the energy balance; cp = 1005 J/(kg·K), gamma = 1.4.",
          "Tt2 = {T2}, isentropic compression with pressure ratio {rp}, Tt4 = {T4}, heating value {Qr}, complete combustion, fuel mass neglected, cp = 1005 J/(kg·K), gamma = 1.4. Find the fuel-air ratio."],
         "fuel-air ratio", ("dimensionless",), lambda q: CP * (q.T4 - q.T2 * n(q.rp) ** (1 / 3.5)) / q.Qr, "compressor exit T3 = T2 rp^((gamma-1)/gamma), then f = cp (T4 - T3) / Q.", "T3 = T2 * rp ** (0.4 / 1.4)\nans = 1005 * (T4 - T3) / Qr"),
    make("beam_midspan_mass_frequency", "vibration", 3, "Find the natural frequency, in cycles per second, of a mass at the middle of a massless simply supported beam.",
         [YOUNG, P("I", "second moment of area", 5, 5000, "cm**4", log=True), P("L", "span", 0.5, 6, "m", ("ft",), sig=2), P("m", "mass", 2, 900, "kg", ("lb",), log=True)],
         ["An engine of {m} stands at the middle of a light simply supported beam with a span of {L}. E = {E}, I = {I}. What is the vertical natural frequency in cycles per second?", "Mass {m} at midspan of a massless beam on two simple supports: span {L}, E = {E}, I = {I}. Find the natural frequency in Hz."],
         "natural frequency", ("Hz",), lambda q: hz(sqrt(48 * q.E * q.I / q.L**3 / q.m)), "midspan stiffness k = 48 E I / L^3, then f = sqrt(k / m) / (2 pi).", "k = 48 * E * I / L ** 3\nans = sqrt(k / m) / (2 * pi)", valid=lambda q: 0.5 < hz(sqrt(48 * q.E * q.I / q.L**3 / q.m)).m < 400),
]

CHAINS_TEST = [
    make("hohmann_total_delta_v", "space_dynamics", 3, f"Find the total delta-v of a two-burn transfer along the ellipse that touches both circular Earth orbits (Hohmann transfer). {EARTH}",
         [P("h1", "altitude of the first circular orbit", 180, 1500, "km", ALT), P("h2", "altitude of the second circular orbit", lambda c: c["h1"] + 800, 36_000, "km", ALT, log=True)],
         [f"A satellite moves from a circular orbit at an altitude of {{h1}} to a circular orbit at {{h2}} with a Hohmann transfer. What total delta-v does it need? {EARTH}", f"Two impulsive burns take a spacecraft from a {{h1}} circular orbit to a {{h2}} circular orbit along a tangential ellipse. Find the sum of both burns. {EARTH}"],
         "total delta-v", ("km/s", "m/s"), lambda q: (lambda r1, r2: sqrt(MU * (2 / r1 - 2 / (r1 + r2))) - sqrt(MU / r1) + sqrt(MU / r2) - sqrt(MU * (2 / r2 - 2 / (r1 + r2))))(RE + q.h1, RE + q.h2),
         "circular speeds at both radii, speeds at perigee and apogee of the transfer ellipse from vis-viva; add the two differences.",
         EARTH_CODE + "r1, r2 = Re + h1, Re + h2\na = (r1 + r2) / 2\ndv1 = sqrt(mu * (2 / r1 - 1 / a)) - sqrt(mu / r1)\ndv2 = sqrt(mu / r2) - sqrt(mu * (2 / r2 - 1 / a))\nans = dv1 + dv2"),
    make("pitot_pressure_in_supersonic_flow", "gas_dynamics", 3, f"Find the pressure a pitot tube measures in a supersonic air flow. A normal shock stands in front of the tube. {AIR}",
         [P("p1", "static pressure of the free stream", 3, 100, "kPa", ("psi",), log=True), P("M1", "free-stream Mach number", 1.3, 4)],
         [f"A pitot tube points into a Mach {{M1}} air stream with a static pressure of {{p1}}. A normal shock forms ahead of it. What pressure does it measure? {AIR}", f"Supersonic wind tunnel: M = {{M1}}, static pressure {{p1}}. Find the stagnation pressure behind the bow shock at a pitot probe. {AIR}"],
         "pitot pressure", ("kPa", "psi"), lambda q: q.p1 * gd.shock_p(n(q.M1)) * gd.p_ratio(gd.shock_m2(n(q.M1))), "static pressure and Mach number behind the normal shock, then the isentropic stagnation pressure there.",
         "p2 = p1 * (1 + 2.8 / 2.4 * (M1 ** 2 - 1))\nM2 = sqrt((1 + 0.2 * M1 ** 2) / (1.4 * M1 ** 2 - 0.2))\nans = p2 * (1 + 0.2 * M2 ** 2) ** 3.5"),
    make("shaft_bending_and_torsion", "strength_of_materials", 3, "Find the von Mises stress at the surface of a solid round shaft under a bending moment and a torque.",
         [P("Mb", "bending moment", 50, 9000, "N*m", log=True), P("Tq", "torque", lambda c: 0.3 * c["Mb"], lambda c: 3 * c["Mb"], "N*m"), P("d", "shaft diameter", 20, 150, "mm", ("inch",))],
         ["A solid shaft with a diameter of {d} carries a bending moment of {Mb} and a torque of {Tq} at the same section. What is the von Mises stress at its surface?", "Combined bending ({Mb}) and torsion ({Tq}) of a solid round shaft, diameter {d}. Find the maximum von Mises equivalent stress."],
         "von Mises stress", ("MPa", "ksi"), lambda q: sqrt((32 * q.Mb / (math.pi * q.d**3)) ** 2 + 3 * (16 * q.Tq / (math.pi * q.d**3)) ** 2), "bending stress 32 M / (pi d^3), shear stress 16 T / (pi d^3), then sqrt(s^2 + 3 t^2).",
         "I = pi * d ** 4 / 64\ns = Mb * d / 2 / I\nt = Tq * d / 2 / (2 * I)\nans = sqrt(s ** 2 + 3 * t ** 2)", valid=lambda q: 5 < (32 * q.Mb / (math.pi * q.d**3)).m_as("MPa") < 400),
    make("turbine_exit_temperature_from_pressure_ratio", "engines", 3, "Find the stagnation temperature behind the turbine of a turbojet. The turbine only drives the compressor; mass flow and cp are the same in both. Use gamma = 1.4.",
         [P("T2", "compressor inlet stagnation temperature", 220, 320, "K"), P("rp", "compressor pressure ratio", 4, 30), P("eta", "isentropic efficiency of the compressor", 0.78, 0.92, sig=2), P("T4", "turbine inlet stagnation temperature", 1250, 1900, "K")],
         ["A turbojet compressor (pressure ratio {rp}, isentropic efficiency {eta}) takes in air at a stagnation temperature of {T2}. The turbine inlet is at {T4}, and the turbine only drives the compressor. With equal mass flow and cp, what is the stagnation temperature behind the turbine? Use gamma = 1.4.",
          "Tt2 = {T2}, compressor pressure ratio {rp}, compressor efficiency {eta}, Tt4 = {T4}, gamma = 1.4 everywhere, turbine work equal to compressor work per unit mass. Find Tt5."],
         "turbine exit stagnation temperature", ("K",), lambda q: q.T4 - q.T2 * (n(q.rp) ** (1 / 3.5) - 1) / n(q.eta), "compressor temperature rise from pressure ratio and efficiency; the turbine drops by the same amount.", "rise = T2 * (rp ** (0.4 / 1.4) - 1) / eta\nans = T4 - rise"),
    make("wing_induced_drag_at_angle", "fluid_mechanics", 3, "Find the induced drag coefficient of a finite wing at an angle of attack with lifting-line theory. The section lift curve slope is 2 pi per radian.",
         [P("al", "angle of attack measured from zero lift", 3, 11, "deg", sig=2), P("AR", "aspect ratio", 4, 16), P("e", "span efficiency factor", 0.75, 0.98, sig=2)],
         ["A wing with an aspect ratio of {AR} and a span efficiency factor of {e} flies {al} above its zero-lift angle. The section lift curve slope is 2 pi per radian. What is its induced drag coefficient?", "Lifting-line theory: AR = {AR}, e = {e}, section slope 2 pi per rad, angle {al} above zero lift. Find C_Di."],
         "induced drag coefficient", ("dimensionless",), lambda q: Q_((2 * math.pi / (1 + 2 / (n(q.e) * n(q.AR))) * rad(q.al)) ** 2 / (math.pi * n(q.e) * n(q.AR)), "dimensionless"), "wing lift slope a = a0 / (1 + a0 / (pi e AR)), CL = a alpha, CDi = CL^2 / (pi e AR).",
         "a0 = 2 * pi\na = a0 / (1 + a0 / (pi * e * AR))\nCL = a * al\nans = CL ** 2 / (pi * e * AR)"),
    make("supersonic_plate_lift_at_altitude", "gas_dynamics", 3, "Find the lift force on a thin flat wing in supersonic flight in the International Standard Atmosphere with linearised (Ackeret) theory. gamma = 1.4.",
         [H, P("M", "Mach number", 1.4, 3), P("al", "angle of attack", 1, 6, "deg", sig=2), P("S", "wing area", 5, 80, "m**2", ("ft**2",))],
         ["A thin flat wing with an area of {S} flies at Mach {M} at {h} (ISA) with an angle of attack of {al}. What lift does linearised supersonic theory give? Use gamma = 1.4.", "Ackeret theory, flat plate wing: S = {S}, M = {M}, alpha = {al}, ISA altitude {h}. Find the lift force."],
         "lift", ("kN", "lbf"), lambda q: 0.7 * isa_pressure(q.h) * q.M**2 * q.S * 4 * rad(q.al) / math.sqrt(n(q.M) ** 2 - 1), "ISA pressure, dynamic pressure q = gamma p M^2 / 2, cl = 4 alpha / sqrt(M^2 - 1), L = q S cl.",
         ISA_CODE + "V = M * sqrt(1.4 * R * T)\nq = 0.5 * rho * V ** 2\ncl = 4 * al / sqrt(M ** 2 - 1)\nans = q * S * cl"),
    make("delta_v_from_chamber_conditions", "rockets", 3, "Find the ideal delta-v of a rocket stage from its chamber and nozzle conditions and its masses. The universal gas constant is 8.314 J/(mol·K). The nozzle is ideal and fully expanded.",
         [P("Tc", "chamber temperature", 2200, 3600, "K"), P("Mw", "molar mass of the gas", 10, 28, "g/mol"), P("gamma", "ratio of specific heats", 1.15, 1.3), P("pr", "chamber pressure over exit pressure", 20, 400), P("m0", "initial mass", 1000, 300_000, "kg", ("lb",), log=True), P("mf", "final mass", lambda c: 0.12 * c["m0"], lambda c: 0.5 * c["m0"], "kg", ("lb",))],
         ["A rocket stage burns from {m0} down to {mf}. Its chamber gas has a temperature of {Tc}, a molar mass of {Mw} and gamma = {gamma}. The pressure ratio between chamber and nozzle exit is {pr}. What is its ideal delta-v? Ru = 8.314 J/(mol·K), fully expanded nozzle.",
          "Ideal nozzle with Tc = {Tc}, M = {Mw}, gamma = {gamma}, pc/pe = {pr} (Ru = 8.314 J/(mol·K), fully expanded). The vehicle mass falls from {m0} to {mf}. Find the ideal velocity gain."],
         "delta-v", ("m/s", "km/s"), lambda q: sqrt(2 * n(q.gamma) / (n(q.gamma) - 1) * Q_(8.314, "J/(mol*K)") / q.Mw * q.Tc * (1 - n(q.pr) ** (-(n(q.gamma) - 1) / n(q.gamma)))) * math.log(n(q.m0 / q.mf)), "exhaust speed of the ideal nozzle, then delta-v = Ve ln(m0 / mf).",
         "Rg = 8.314 / Mw\ncp = gamma * Rg / (gamma - 1)\nTe = Tc / pr ** ((gamma - 1) / gamma)\nVe = sqrt(2 * cp * (Tc - Te))\nans = Ve * log(m0 / mf)"),
    make("equivalent_airspeed_from_mach", "flight_mechanics", 3, "Find the equivalent airspeed of an aircraft from its Mach number in the International Standard Atmosphere.",
         [H, P("M", "Mach number", 0.3, 1.8)],
         ["An aircraft cruises at Mach {M} at an altitude of {h} on a standard day. What is its equivalent airspeed?", "ISA altitude {h}, Mach number {M}: find the equivalent airspeed."],
         "equivalent airspeed", ("m/s", "kt"), lambda q: n(q.M) * isa_speed_of_sound(q.h) * sqrt(isa_density(q.h) / isa_density(0)), "true airspeed M sqrt(gamma R T), then EAS = TAS sqrt(rho / rho0).", ISA_CODE + "V = M * sqrt(gamma * R * T)\nans = V * sqrt(rho * R * T0 / p0)"),
]
TEMPLATES = CHAINS_TRAIN + CHAINS_VAL + CHAINS_TEST
