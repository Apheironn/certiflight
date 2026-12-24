"""Flight mechanics topics of the GATE 2026 Aerospace syllabus that version 1 does not cover.

Load factor in a turn and stall speed under load are left out on purpose: together they are the `banked_stall_speed` test.
"""

from __future__ import annotations

import math

from ..physics import P0, T0, G, isa_density, sqrt
from ..units import G0, Q_
from .aerodynamics import wing_loading_center
from .worked import P, make

F = "flight_mechanics"
SPD = ("kt", "km/h")
LEN = ("ft",)


def n(x) -> float:
    return x.m_as("dimensionless")


def mass(lo=800, hi=250_000):
    return P("m", "aircraft mass", lo, hi, "kg", ("lb",), log=True)


def area():
    return P("S", "wing area", lambda c: c["m"] / (1.3 * wing_loading_center(c["m"])),
             lambda c: c["m"] / (0.77 * wing_loading_center(c["m"])), "m**2", ("ft**2",))


ISA_CODE = """T = T0 - 0.0065 * h if h <= 11000 else 216.65
p = p0 * (T / T0) ** (g0 / (R * 0.0065)) if h <= 11000 else p0 * (216.65 / T0) ** (g0 / (R * 0.0065)) * exp(-g0 * (h - 11000) / (R * 216.65))
rho = p / (R * T)
"""

TEMPLATES = [
    make("equivalent_airspeed", F, 2, "Find the equivalent airspeed of an aircraft in the International Standard Atmosphere.",
         [P("V", "true airspeed", 60, 280, "m/s", SPD), P("h", "geopotential altitude", 500, 16_000, "m", LEN)],
         ["An aircraft flies at a true airspeed of {V} at a geopotential altitude of {h} in the standard atmosphere. What is its equivalent airspeed?",
          "At {h} (ISA) the true airspeed of a jet is {V}. Which equivalent airspeed does that correspond to?"],
         "equivalent airspeed", ("m/s", "kt"), lambda q: q.V * sqrt(isa_density(q.h) / isa_density(0)),
         "the ISA model gives the density at the altitude; EAS = TAS sqrt(rho / rho0).",
         ISA_CODE + "rho0 = p0 / (R * T0)\nans = V * sqrt(rho / rho0)"),
    make("pressure_altitude", F, 2, "Find the pressure altitude in the International Standard Atmosphere (below 11 km).",
         [P("p", "static pressure", 24, 98, "kPa", ("psi",))],
         ["An altimeter set to 1013.25 hPa senses a static pressure of {p}. Which pressure altitude does it show? Use the standard atmosphere below 11 km.",
          "The static pressure outside an aircraft is {p}. What is the pressure altitude, taking the ISA troposphere?"],
         "pressure altitude", ("m", "ft"), lambda q: Q_(T0 / 0.0065 * (1 - (q.p.m_as("Pa") / P0) ** (287.05287 * 0.0065 / G)), "m"),
         "invert the ISA pressure law of the troposphere, p = p0 (1 - L h / T0)^(g0 / (R L)), for h.",
         "L = 0.0065\nans = T0 / L * (1 - (p / p0) ** (R * L / g0))"),
    make("climb_angle", F, 1, "Find the steady climb angle of an aircraft (thrust along the flight path).",
         [mass(), P("D", "drag", lambda c: 0.05e-3 * G * c["m"], lambda c: 0.11e-3 * G * c["m"], "kN", ("lbf",)),
          P("T", "thrust", lambda c: 1.4 * c["D"], lambda c: 4 * c["D"], "kN", ("lbf",))],
         ["An aircraft of mass {m} climbs steadily with a thrust of {T} along the flight path and a drag of {D}. What is its climb angle?",
          "In a steady climb the engines give {T} and the drag is {D}. The mass is {m}. At what angle does the airplane climb?"],
         "climb angle", ("deg",), lambda q: Q_(math.asin(n((q.T - q.D) / (q.m * G0))), "rad"),
         "in a steady climb the excess thrust balances the weight component along the path: sin(angle) = (T - D) / (m g).",
         "ans = asin((T - D) / (m * g0))"),
    make("glide_sink_rate", F, 1, "Find the rate of descent in a steady power-off glide.",
         [P("V", "airspeed along the glide path", 20, 110, "m/s", SPD), P("LD", "lift-to-drag ratio", 6, 40)],
         ["A glider descends without power at {V} along its path with a lift-to-drag ratio of {LD}. What is its rate of descent?",
          "With the engine off, an airplane glides steadily at {V} and L/D = {LD}. How fast does it lose height?"],
         "rate of descent", ("m/s", "ft/min"), lambda q: q.V * math.sin(math.atan(1 / n(q.LD))),
         "the glide angle follows from tan(angle) = 1 / (L/D); the sink rate is V sin(angle).", "angle = atan(1 / LD)\nans = V * sin(angle)"),
    make("minimum_drag_speed", F, 2, "Find the true airspeed for minimum drag in level flight. The drag polar is CD = CD0 + K CL^2.",
         [mass(), area(), P("rho", "air density", 0.35, 1.225, "kg/m**3", ("slug/ft**3",)), P("CD0", "CD0", 0.015, 0.035, sig=2),
          P("K", "K", 0.03, 0.08, sig=2)],
         ["An airplane of mass {m} and wing area {S} has the drag polar CD = {CD0} + {K} CL^2. At which true airspeed is its drag in level flight lowest in air of density {rho}?",
          "Find the level-flight speed for maximum lift-to-drag ratio of an aircraft with mass {m}, wing area {S}, CD0 = {CD0} and induced drag factor K = {K}, where the air density is {rho}."],
         "true airspeed", ("m/s", "kt"), lambda q: sqrt(2 * q.m * G0 / (q.rho * q.S) * math.sqrt(n(q.K / q.CD0))),
         "drag is lowest where CD0 = K CL^2, so CL = sqrt(CD0 / K); then V = sqrt(2 m g / (rho S CL)).",
         "CL = sqrt(CD0 / K)\nans = sqrt(2 * m * g0 / (rho * S * CL))"),
    make("pull_up_load_factor", F, 1, "Find the load factor at the bottom of a pull-up in a vertical plane.",
         [P("V", "true airspeed", 60, 300, "m/s", SPD), P("r", "radius of the path", lambda c: c["V"] ** 2 / 60, lambda c: c["V"] ** 2 / 8, "m", LEN)],
         ["A pilot pulls out of a dive at {V} along a circular path of radius {r}. What is the load factor at the lowest point?",
          "At the bottom of a loop of radius {r} an aircraft flies at {V}. Find the load factor there."],
         "load factor", ("dimensionless",), lambda q: 1 + q.V**2 / (G0 * q.r),
         "at the lowest point lift carries the weight and the centripetal force: n = 1 + V^2 / (g r).", "ans = 1 + V ** 2 / (g0 * r)"),
    make("takeoff_roll", F, 2, "Find the ground roll of an airplane up to lift-off. Take the net accelerating force as constant.",
         [mass(), P("FN", "net accelerating force", lambda c: 1.2e-3 * c["m"], lambda c: 3.5e-3 * c["m"], "kN", ("lbf",)),
          P("V", "lift-off speed", 30, 90, "m/s", SPD)],
         ["During take-off a constant net force of {FN} accelerates an airplane of mass {m}. How long is the ground roll until the lift-off speed of {V}?",
          "An aircraft of mass {m} lifts off at {V}. The net force along the runway is {FN} and stays constant. Compute the take-off ground run."],
         "ground roll", ("m", "ft"), lambda q: q.m * q.V**2 / (2 * q.FN),
         "constant acceleration a = F / m from rest, so s = V^2 / (2 a).", "a = FN / m\nans = V ** 2 / (2 * a)"),
    make("landing_roll", F, 1, "Find the braking distance after touchdown on a level runway. Only the wheel brakes act; lift, drag and reverse thrust are neglected.",
         [P("V", "touchdown speed", 25, 85, "m/s", SPD), P("mub", "braking friction coefficient", 0.15, 0.6, sig=2)],
         ["An airplane touches down at {V} and brakes with a friction coefficient of {mub}. Neglecting lift, drag and reverse thrust, how far does it roll?",
          "Brakes alone stop an aircraft from {V}; the friction coefficient is {mub} and the full weight is on the wheels. Find the ground run."],
         "braking distance", ("m", "ft"), lambda q: q.V**2 / (2 * q.mub * G0),
         "friction gives the deceleration mu g, so s = V^2 / (2 mu g).", "ans = V ** 2 / (2 * mub * g0)"),
    make("crosswind_ground_speed", F, 1, "Find the ground speed of an aircraft that holds its straight track in a pure crosswind.",
         [P("V", "true airspeed", 50, 260, "m/s", SPD), P("w", "crosswind perpendicular to the track", 5, lambda c: 0.45 * c["V"], "m/s", SPD)],
         ["An aircraft with a true airspeed of {V} holds its track although a wind of {w} blows at right angles to that track. What is its ground speed?",
          "The wind is {w}, exactly across the desired track, and the true airspeed is {V}. Find the speed over the ground along the track."],
         "ground speed", ("m/s", "kt"), lambda q: sqrt(q.V**2 - q.w**2),
         "the nose points into the wind, so airspeed is the hypotenuse: ground speed = sqrt(V^2 - w^2).", "ans = sqrt(V ** 2 - w ** 2)"),
    make("crab_angle", F, 1, "Find the crab angle an aircraft needs to hold its track in a pure crosswind.",
         [P("V", "true airspeed", 40, 250, "m/s", SPD), P("w", "crosswind perpendicular to the track", 3, lambda c: 0.4 * c["V"], "m/s", SPD)],
         ["A wind of {w} blows at right angles to the desired track of an aircraft flying at a true airspeed of {V}. By what angle must it turn its nose into the wind?",
          "An airplane approaches at {V} with a direct crosswind of {w}. Which crab angle keeps it on the runway centreline?"],
         "crab angle", ("deg",), lambda q: Q_(math.asin(n(q.w / q.V)), "rad"),
         "the crosswind must equal the sideways part of the airspeed: sin(angle) = w / V.", "ans = asin(w / V)"),
    make("tail_volume_ratio", F, 1, "Find the horizontal tail volume ratio of an airplane.",
         [P("S", "wing area", 12, 400, "m**2", ("ft**2",), log=True), P("c", "mean aerodynamic chord", 1.2, 8, "m", LEN, sig=2),
          P("St", "tail area", lambda q: 0.15 * q["S"], lambda q: 0.3 * q["S"], "m**2", ("ft**2",)),
          P("lt", "distance from the centre of gravity to the tail aerodynamic centre", lambda q: 2.2 * q["c"], lambda q: 4 * q["c"], "m", LEN)],
         ["An airplane has a wing area of {S}, a mean aerodynamic chord of {c} and a horizontal tail of {St} whose aerodynamic centre lies {lt} behind the centre of gravity. What is the tail volume ratio?",
          "Compute the horizontal tail volume coefficient: tail area {St}, tail arm {lt}, wing area {S}, mean chord {c}."],
         "tail volume ratio", ("dimensionless",), lambda q: q.St * q.lt / (q.S * q.c),
         "the tail volume ratio is VH = St lt / (S c).", "ans = St * lt / (S * c)"),
    make("stick_fixed_neutral_point", F, 2, "Find the stick-fixed neutral point as a fraction of the mean chord. The tail efficiency is 1 and the fuselage is ignored.",
         [P("xac", "wing aerodynamic centre (fraction of the chord)", 0.22, 0.28, sig=2), P("VH", "tail volume ratio", 0.35, 1.1),
          P("aw", "wing lift curve slope per rad", 4.2, 6), P("at", "tail lift curve slope per rad", 3, 4.6), P("deda", "downwash gradient d(epsilon)/d(alpha)", 0.2, 0.5, sig=2)],
         ["The aerodynamic centre of a wing lies at {xac} of the mean chord. The lift curve slopes of wing and tail are {aw} and {at} per radian, the tail volume ratio is {VH} and the downwash gradient is {deda}. With a tail efficiency of 1 and no fuselage effect, where is the stick-fixed neutral point, as a fraction of the chord?",
          "Locate the stick-fixed neutral point (fraction of the mean chord) of a wing-tail combination with h_ac = {xac}, V_H = {VH}, a_wing = {aw} per rad, a_tail = {at} per rad and d(epsilon)/d(alpha) = {deda}. Ignore the fuselage; the tail efficiency is 1."],
         "neutral point position", ("dimensionless",), lambda q: q.xac + q.VH * q.at / q.aw * (1 - q.deda),
         "the tail moves the neutral point back: hn = hac + VH (at / aw) (1 - d(epsilon)/d(alpha)).", "ans = xac + VH * at / aw * (1 - deda)"),
    make("static_margin", F, 1, "Find the static margin of an airplane as a fraction of the mean chord.",
         [P("CLa", "lift curve slope of the airplane per rad", 4, 6.2), P("Cma", "magnitude of the (negative) pitching moment slope dCm/d(alpha) per rad", 0.2, 1.4)],
         ["The pitching moment slope of a statically stable airplane is -{Cma} per radian and its lift curve slope is {CLa} per radian. How large is the static margin, as a fraction of the mean chord?",
          "For an airplane dCL/d(alpha) = {CLa} per rad and dCm/d(alpha) = -{Cma} per rad about the centre of gravity. Find the static margin (fraction of the chord)."],
         "static margin", ("dimensionless",), lambda q: q.Cma / q.CLa,
         "dCm/d(alpha) = -dCL/d(alpha) * static margin, so the margin is the ratio of the two slopes.", "ans = Cma / CLa"),
    make("phugoid_period", F, 1, "Find the period of the phugoid with Lanchester's approximation.",
         [P("V", "true airspeed", 40, 280, "m/s", SPD)],
         ["Using Lanchester's approximation, what is the period of the phugoid motion of an aircraft trimmed at {V}?",
          "An airplane cruises at {V}. Estimate its phugoid period with the Lanchester formula."],
         "phugoid period", ("s",), lambda q: math.sqrt(2) * math.pi * q.V / G0,
         "Lanchester: exchange of height and speed at constant angle of attack gives T = sqrt(2) pi V / g.", "ans = sqrt(2) * pi * V / g0"),
    make("gust_load_factor", F, 2, "Find the load factor when an airplane in level flight meets a sharp-edged upward gust. No gust alleviation.",
         [mass(1500), area(), P("rho", "air density", 0.4, 1.225, "kg/m**3", ("slug/ft**3",)), P("V", "true airspeed", 70, 240, "m/s", SPD),
          P("a", "lift curve slope per rad", 4, 6, sig=2), P("U", "gust speed", 4, 15, "m/s", ("ft/s",))],
         ["An airplane of mass {m} with wing area {S} and a lift curve slope of {a} per radian flies level at {V} in air of density {rho}. It enters a sharp-edged vertical gust of {U}. What load factor results, without gust alleviation?",
          "Level flight at {V}, air density {rho}, mass {m}, wing area {S}, lift curve slope {a} per rad. An upward sharp-edged gust of {U} hits. Find the total load factor (alleviation factor 1)."],
         "load factor", ("dimensionless",), lambda q: 1 + q.rho * q.V * q.U * q.a * q.S / (2 * q.m * G0),
         "the gust raises the angle of attack by U / V, so n = 1 + rho V U a S / (2 m g).", "ans = 1 + rho * V * U * a * S / (2 * m * g0)",
         valid=lambda q: n(q.rho * q.V * q.U * q.a * q.S / (2 * q.m * G0)) < 4),
    make("service_ceiling", F, 2, "Find the altitude at which the best climb rate has dropped to the given residual value. It falls linearly from sea level to zero at the absolute ceiling.",
         [P("RC0", "best climb rate at sea level", 4, 60, "m/s", ("ft/min",)), P("H", "absolute ceiling", 4000, 17_000, "m", LEN),
          P("RCs", "residual climb rate", 0.4, 2.6, "m/s", ("ft/min",), sig=2)],
         ["The best climb rate of an airplane falls linearly with altitude, from {RC0} at sea level to zero at its absolute ceiling of {H}. At what altitude can it still climb at {RCs}?",
          "Sea-level climb rate {RC0}, absolute ceiling {H}, linear variation in between. The service ceiling is defined by a climb rate of {RCs}. Where is it?"],
         "altitude", ("m", "ft"), lambda q: q.H * (1 - q.RCs / q.RC0),
         "linear variation RC = RC0 (1 - h / H), solved for h.", "ans = H * (1 - RCs / RC0)", keep=("RCs",)),  # 100 ft/min is the usual definition
    make("hinge_moment", F, 1, "Find the hinge moment of a control surface.",
         [P("Ch", "hinge moment coefficient", 0.01, 0.12, sig=2), P("rho", "air density", 0.4, 1.225, "kg/m**3", ("slug/ft**3",)),
          P("V", "true airspeed", 40, 230, "m/s", SPD), P("Se", "control surface area", 0.4, 12, "m**2", ("ft**2",), log=True, sig=2), P("ce", "control surface chord", 0.2, 1.4, "m", LEN, sig=2)],
         ["An elevator of area {Se} and chord {ce} has a hinge moment coefficient of {Ch}, based on its own area and chord. What is the hinge moment at {V} in air of density {rho}?",
          "Find the hinge moment on a control surface (area {Se}, chord {ce}, C_h = {Ch}) when the airplane flies at {V} and the air density is {rho}."],
         "hinge moment", ("N*m",), lambda q: q.Ch * 0.5 * q.rho * q.V**2 * q.Se * q.ce,
         "H = Ch q Se ce with q = rho V^2 / 2.", "q = 0.5 * rho * V ** 2\nans = Ch * q * Se * ce"),
]
