"""Propulsion topics of the GATE 2026 Aerospace syllabus: thermodynamics, cycles, engines, turbomachinery, rockets."""

from __future__ import annotations

import math

from ..physics import sqrt
from ..units import G0, Q_
from .worked import P, make

F, R = "engines", "rockets"
CP = Q_(1005, "J/(kg*K)")
AIR = "Use cp = 1005 J/(kg·K) and gamma = 1.4."
SPD = ("kt", "ft/s")
RU = Q_(8.314, "J/(mol*K)")
MDOT = P("mdot", "air mass flow", 5, 500, "kg/s", ("lb/s",), log=True)
V0 = P("V0", "flight speed", 50, 300, "m/s", SPD)
ISP = P("Isp", "specific impulse", 200, 460, "s")


def n(x) -> float:
    return x.m_as("dimensionless")


ENGINES = [
    make("ideal_gas_mass", F, 1, "Find the mass of air in a tank. Use R = 287 J/(kg·K).",
         [P("p", "absolute pressure", 80, 5000, "kPa", ("psi",), log=True), P("Vol", "volume", 0.05, 50, "m**3", log=True), P("T", "temperature", 220, 600, "K")],
         ["A tank with a volume of {Vol} holds air at an absolute pressure of {p} and a temperature of {T}. What is the mass of the air? Use R = 287 J/(kg·K).", "Air (R = 287 J/(kg·K)) fills {Vol} at {p} absolute and {T}. Find its mass."],
         "mass", ("kg", "lb"), lambda q: q.p * q.Vol / (Q_(287, "J/(kg*K)") * q.T), "ideal gas law: m = p V / (R T).", "ans = p * Vol / (287 * T)"),
    make("carnot_power", F, 1, "Find the largest power a heat engine can deliver between two temperatures.",
         [P("Qh", "heat supplied per unit time", 1, 900, "kW", log=True), P("Th", "temperature of the hot reservoir", 450, 1800, "K"), P("Tc", "temperature of the cold reservoir", 230, 400, "K")],
         ["A heat engine takes in {Qh} at {Th} and rejects heat at {Tc}. What is the largest power it can deliver?", "Find the Carnot limit of the power output: heat input {Qh}, source at {Th}, sink at {Tc}."],
         "maximum power", ("kW",), lambda q: q.Qh * (1 - q.Tc / q.Th), "Carnot efficiency 1 - Tc / Th times the heat input.", "ans = Qh * (1 - Tc / Th)"),
    make("wall_heat_flux", F, 1, "Find the heat flux through a plane wall in steady conduction.",
         [P("kw", "thermal conductivity", 0.05, 50, "W/(m*K)", log=True, sig=2), P("dT", "temperature difference across the wall", 5, 500, "K"), P("t", "wall thickness", 1, 60, "mm", ("inch",), sig=2)],
         ["A plane wall, {t} thick, with a thermal conductivity of {kw} has a temperature difference of {dT} between its faces. What is the steady heat flux?", "Steady conduction: k = {kw}, thickness {t}, temperature difference {dT}. Find the heat flow per unit area."],
         "heat flux", ("kW/m**2",), lambda q: q.kw * q.dT / q.t, "Fourier's law: q = k dT / t.", "ans = kw * dT / t"),
    make("brayton_efficiency", F, 1, "Find the thermal efficiency of an ideal Brayton cycle.",
         [P("rp", "pressure ratio", 3, 45), P("gamma", "ratio of specific heats", 1.3, 1.45)],
         ["What is the thermal efficiency of an ideal Brayton cycle with a pressure ratio of {rp} and gamma = {gamma}?", "An ideal gas turbine works with a pressure ratio of {rp}. The ratio of specific heats is {gamma}. Find its thermal efficiency."],
         "thermal efficiency", ("dimensionless",), lambda q: Q_(1 - n(q.rp) ** (-(n(q.gamma) - 1) / n(q.gamma)), "dimensionless"), "eta = 1 - rp^(-(gamma - 1) / gamma).", "ans = 1 - 1 / rp ** ((gamma - 1) / gamma)"),
    make("ramjet_ideal_efficiency", F, 1, "Find the thermal efficiency of an ideal ramjet from its flight Mach number (isentropic intake and nozzle, gamma = 1.4).",
         [P("M", "flight Mach number", 1.5, 5)],
         ["An ideal ramjet flies at Mach {M}. All its compression comes from the isentropic intake. What is its thermal efficiency? Use gamma = 1.4.", "Find the ideal cycle efficiency of a ramjet at M = {M} (gamma = 1.4)."],
         "thermal efficiency", ("dimensionless",), lambda q: 1 - 1 / (1 + 0.2 * q.M**2), "Brayton cycle with the ram temperature ratio: eta = 1 - T0 / Tt0 = 1 - 1 / (1 + 0.2 M^2).", "ans = 0.2 * M ** 2 / (1 + 0.2 * M ** 2)"),
    make("compressor_exit_temperature", F, 2, "Find the stagnation temperature behind a compressor. Use gamma = 1.4.",
         [P("T1", "inlet stagnation temperature", 220, 320, "K"), P("rp", "pressure ratio", 1.5, 40), P("eta", "isentropic efficiency", 0.75, 0.92, sig=2)],
         ["A compressor takes in air at a stagnation temperature of {T1}. Its pressure ratio is {rp} and its isentropic efficiency {eta}. What is the exit stagnation temperature? Use gamma = 1.4.", "Find the outlet total temperature of an air compressor (gamma = 1.4): inlet {T1}, pressure ratio {rp}, isentropic efficiency {eta}."],
         "exit stagnation temperature", ("K",), lambda q: q.T1 * (1 + (n(q.rp) ** (1 / 3.5) - 1) / n(q.eta)), "the ideal rise is T1 (rp^((gamma-1)/gamma) - 1); divide it by the efficiency and add T1.", "ideal_rise = T1 * (rp ** (0.4 / 1.4) - 1)\nans = T1 + ideal_rise / eta"),
    make("compressor_power", F, 1, "Find the power a compressor needs. Use cp = 1005 J/(kg·K).",
         [MDOT, P("T1", "inlet stagnation temperature", 220, 320, "K"), P("T2", "exit stagnation temperature", 360, 900, "K")],
         ["A compressor raises the stagnation temperature of an air flow of {mdot} from {T1} to {T2}. What power does it need? Use cp = 1005 J/(kg·K).", "Air mass flow {mdot}, total temperature {T1} at the inlet and {T2} at the outlet, cp = 1005 J/(kg·K). Find the compressor power."],
         "compressor power", ("MW", "hp"), lambda q: q.mdot * CP * (q.T2 - q.T1), "P = mdot cp (T2 - T1).", "ans = mdot * 1005 * (T2 - T1)"),
    make("turbine_exit_temperature", F, 2, "Find the stagnation temperature behind a turbine that only drives the compressor. The mass flow and cp are the same in both, and there are no mechanical losses.",
         [P("T2", "compressor inlet stagnation temperature", 220, 320, "K"), P("T3", "compressor exit stagnation temperature", 450, 850, "K"), P("T4", "turbine inlet stagnation temperature", lambda c: c["T3"] + 350, 1900, "K")],
         ["In a turbojet the compressor heats the air from {T2} to {T3} (stagnation values). The turbine inlet is at {T4}. The turbine only drives the compressor; mass flow and cp are equal. What is the stagnation temperature behind the turbine?", "Work balance of a single-spool turbojet: Tt2 = {T2}, Tt3 = {T3}, Tt4 = {T4}, equal mass flow and cp, no losses in the shaft. Find Tt5."],
         "turbine exit stagnation temperature", ("K",), lambda q: q.T4 - (q.T3 - q.T2), "turbine work equals compressor work, so the temperature drop equals the rise T3 - T2.", "ans = T4 - (T3 - T2)"),
    make("fuel_air_ratio", F, 2, "Find the fuel-air ratio of a combustor. Neglect the fuel mass in the energy balance and use cp = 1005 J/(kg·K).",
         [P("T3", "combustor inlet stagnation temperature", 450, 850, "K"), P("T4", "combustor exit stagnation temperature", lambda c: c["T3"] + 350, 1900, "K"), P("Qr", "heating value of the fuel", 40, 48, "MJ/kg"), P("etab", "combustion efficiency", 0.92, 0.99, sig=2)],
         ["A combustor heats air from {T3} to {T4}. The fuel has a heating value of {Qr} and burns with an efficiency of {etab}. What is the fuel-air ratio? Neglect the fuel mass in the energy balance; cp = 1005 J/(kg·K).", "Find the fuel-air ratio: Tt3 = {T3}, Tt4 = {T4}, fuel heating value {Qr}, burner efficiency {etab}, cp = 1005 J/(kg·K), fuel mass negligible."],
         "fuel-air ratio", ("dimensionless",), lambda q: CP * (q.T4 - q.T3) / (q.etab * q.Qr), "f etab Q = cp (T4 - T3).", "ans = 1005 * (T4 - T3) / (etab * Qr)"),
    make("turbojet_thrust", F, 1, "Find the net thrust of a turbojet with a fully expanded exhaust. Neglect the fuel mass flow.",
         [MDOT, V0, P("Ve", "exhaust speed", lambda c: c["V0"] + 150, 900, "m/s", SPD)],
         ["A turbojet swallows {mdot} of air at a flight speed of {V0} and ejects it at {Ve}, fully expanded. Neglecting the fuel flow, what is the net thrust?", "Find the net thrust of a jet engine: air flow {mdot}, flight speed {V0}, jet speed {Ve}, exit pressure equal to ambient, fuel mass neglected."],
         "net thrust", ("kN", "lbf"), lambda q: q.mdot * (q.Ve - q.V0), "momentum balance: F = mdot (Ve - V0).", "ans = mdot * (Ve - V0)"),
    make("turbofan_thrust", F, 2, "Find the net thrust of a turbofan with separate, fully expanded jets. Neglect the fuel mass flow.",
         [P("mc", "core mass flow", 10, 120, "kg/s", ("lb/s",)), P("bpr", "bypass ratio", 0.5, 12), V0, P("Vc", "core jet speed", lambda c: c["V0"] + 150, 750, "m/s", SPD), P("Vf", "fan jet speed", lambda c: c["V0"] + 40, lambda c: c["V0"] + 180, "m/s", SPD)],
         ["A turbofan has a core mass flow of {mc} and a bypass ratio of {bpr}. It flies at {V0}; the core jet leaves at {Vc} and the fan jet at {Vf}, both fully expanded. What is the net thrust without fuel mass?", "Separate-flow turbofan: core flow {mc}, bypass ratio {bpr}, flight speed {V0}, core jet {Vc}, bypass jet {Vf}. Find the net thrust (fuel flow neglected, exit pressures ambient)."],
         "net thrust", ("kN", "lbf"), lambda q: q.mc * (q.Vc - q.V0) + q.bpr * q.mc * (q.Vf - q.V0), "add the momentum gain of the core and of the bypass flow, mf = BPR mc.", "mf = bpr * mc\nans = mc * (Vc - V0) + mf * (Vf - V0)"),
    make("propulsive_efficiency", F, 1, "Find the propulsive (Froude) efficiency of a jet engine. Neglect the fuel mass.", [V0, P("Ve", "jet speed", lambda c: c["V0"] + 60, 900, "m/s", SPD)],
         ["A jet engine flies at {V0} with an exhaust speed of {Ve}. What is its propulsive efficiency?", "Find the Froude efficiency for a flight speed of {V0} and a jet speed of {Ve}."],
         "propulsive efficiency", ("dimensionless",), lambda q: 2 * q.V0 / (q.V0 + q.Ve), "eta_p = 2 V0 / (V0 + Ve).", "ans = 2 / (1 + Ve / V0)"),
    make("engine_thermal_efficiency", F, 2, "Find the thermal efficiency of a turbojet: gain of kinetic energy of the air per unit time over the heat released by the fuel. Neglect the fuel mass in the jet.",
         [MDOT, P("mf", "fuel mass flow", lambda c: 0.012 * c["mdot"], lambda c: 0.03 * c["mdot"], "kg/s", ("lb/s",)), V0, P("Ve", "jet speed", lambda c: c["V0"] + 300, 1000, "m/s", SPD), P("Qr", "heating value of the fuel", 40, 48, "MJ/kg")],
         ["A turbojet takes in {mdot} of air at {V0} and accelerates it to {Ve}. It burns {mf} of fuel with a heating value of {Qr}. What is its thermal efficiency? Neglect the fuel mass in the jet.", "Find the thermal efficiency: air flow {mdot}, fuel flow {mf}, heating value {Qr}, flight speed {V0}, jet speed {Ve} (kinetic energy gain of the air over fuel heat)."],
         "thermal efficiency", ("dimensionless",), lambda q: q.mdot * (q.Ve**2 - q.V0**2) / (2 * q.mf * q.Qr), "eta_th = mdot (Ve^2 - V0^2) / 2 divided by mf Q.", "ans = 0.5 * mdot * (Ve ** 2 - V0 ** 2) / (mf * Qr)",
         valid=lambda q: n(q.mdot * (q.Ve**2 - q.V0**2) / (2 * q.mf * q.Qr)) < 0.6),
    make("thrust_specific_fuel_consumption", F, 1, "Find the thrust-specific fuel consumption of an engine.",
         [P("mf", "fuel mass flow", 0.1, 4, "kg/s", ("lb/s",)), P("Fn", "net thrust", lambda c: 35 * c["mf"], lambda c: 90 * c["mf"], "kN", ("lbf",))],
         ["An engine burns {mf} of fuel and delivers a net thrust of {Fn}. What is its thrust-specific fuel consumption?", "Fuel flow {mf}, thrust {Fn}: find the TSFC."],
         "thrust-specific fuel consumption", ("mg/(N*s)", "lb/(lbf*h)"), lambda q: q.mf / q.Fn, "TSFC = fuel mass flow / thrust.", "ans = mf / Fn"),
    make("compressor_stage_work", F, 1, "Find the work per unit mass of an axial compressor stage (Euler equation).",
         [P("U", "blade speed", 150, 420, "m/s", ("ft/s",)), P("c1", "swirl (tangential) velocity in front of the rotor", 5, 120, "m/s", ("ft/s",)), P("c2", "swirl (tangential) velocity behind the rotor", lambda c: c["c1"] + 40, lambda c: 0.85 * c["U"] + 30, "m/s", ("ft/s",))],
         ["The rotor of an axial compressor stage moves at a blade speed of {U}. It raises the tangential velocity of the air from {c1} to {c2} in the direction of rotation. How much work does it do per kilogram of air?", "Euler turbomachine equation: U = {U}, swirl velocity {c1} before and {c2} after the rotor. Find the specific work."],
         "work per unit mass", ("kJ/kg",), lambda q: q.U * (q.c2 - q.c1), "Euler: w = U (c_theta2 - c_theta1).", "ans = U * (c2 - c1)", valid=lambda q: q.c2 > q.c1 * 1.1),
    make("degree_of_reaction", F, 2, "Find the degree of reaction of an axial compressor stage with constant axial velocity and equal velocities at stage inlet and outlet.",
         [P("U", "blade speed", 180, 400, "m/s", ("ft/s",)), P("c1", "swirl (tangential) velocity in front of the rotor", 5, 110, "m/s", ("ft/s",)), P("c2", "swirl (tangential) velocity behind the rotor", lambda c: c["c1"] + 40, lambda c: 0.8 * c["U"], "m/s", ("ft/s",))],
         ["An axial compressor stage with constant axial velocity has a blade speed of {U} and swirl velocities of {c1} before and {c2} behind the rotor. The flow leaves the stage as it entered. What is the degree of reaction?", "Repeating axial stage, constant axial velocity: U = {U}, c_theta1 = {c1}, c_theta2 = {c2}. Find the degree of reaction."],
         "degree of reaction", ("dimensionless",), lambda q: 1 - (q.c1 + q.c2) / (2 * q.U), "for a repeating stage with constant axial velocity R = 1 - (c_theta1 + c_theta2) / (2 U).", "ans = 1 - (c1 + c2) / (2 * U)", valid=lambda q: q.c2 > q.c1),
    make("centrifugal_compressor_work", F, 2, "Find the work per unit mass of a centrifugal compressor with radial blades and no swirl at the inlet.",
         [P("N", "rotation speed", 6000, 45_000, "rpm"), P("D2", "impeller tip diameter", lambda c: 5.5e6 / c["N"], lambda c: 9.5e6 / c["N"], "mm", ("inch",)), P("sig", "slip factor", 0.85, 0.95, sig=2)],
         ["A centrifugal compressor with radial blades turns at {N}. The impeller tip diameter is {D2} and the slip factor {sig}; the inlet flow has no swirl. What is the work per kilogram of air?", "Radial-bladed impeller, tip diameter {D2}, speed {N}, slip factor {sig}, no pre-swirl. Find the specific work."],
         "work per unit mass", ("kJ/kg",), lambda q: q.sig * (q.N.to("rad/s").m * Q_(1, "1/s") * q.D2 / 2) ** 2, "tip speed U2 = omega D2 / 2; the swirl at the exit is sigma U2, so w = sigma U2^2.", "U2 = N * D2 / 2\nans = sig * U2 ** 2"),
]

ROCKETS = [
    make("rocket_thrust_with_pressure", R, 1, "Find the thrust of a rocket engine, including the pressure term.",
         [P("mdot", "propellant mass flow", 5, 900, "kg/s", ("lb/s",), log=True), P("Ve", "exhaust speed", 2000, 4400, "m/s", ("ft/s", "km/s")), P("pe", "nozzle exit pressure", 5, 120, "kPa", ("psi",)), P("pa", "ambient pressure", 1, 101, "kPa", ("psi",)),
          P("Ae", "nozzle exit area", lambda c: 0.004 * c["mdot"], lambda c: 0.012 * c["mdot"], "m**2", ("ft**2",), sig=2)],
         ["A rocket engine burns {mdot} of propellant and expels it at {Ve}. The pressure in the exit plane is {pe}, the ambient pressure {pa} and the exit area {Ae}. What is the thrust?", "Find the rocket thrust with the pressure term: mdot = {mdot}, Ve = {Ve}, pe = {pe}, pa = {pa}, Ae = {Ae}."],
         "thrust", ("kN", "lbf"), lambda q: q.mdot * q.Ve + (q.pe - q.pa) * q.Ae, "F = mdot Ve + (pe - pa) Ae.", "ans = mdot * Ve + (pe - pa) * Ae", keep=("pe", "Ae")),  # a reader may assume pe = pa
    make("characteristic_velocity", R, 1, "Find the characteristic velocity c* of a rocket engine.",
         [P("mdot", "propellant mass flow", 2, 600, "kg/s", ("lb/s",), log=True), P("pc", "chamber pressure", 1.5, 20, "MPa", ("psi",)), P("At", "throat area", lambda c: 1400e4 * c["mdot"] / (c["pc"] * 1e6), lambda c: 2300e4 * c["mdot"] / (c["pc"] * 1e6), "cm**2")],
         ["A rocket engine has a chamber pressure of {pc}, a throat area of {At} and a propellant flow of {mdot}. What is its characteristic velocity?", "Find c* from pc = {pc}, At = {At} and mdot = {mdot}."],
         "characteristic velocity", ("m/s", "ft/s"), lambda q: q.pc * q.At / q.mdot, "c* = pc At / mdot.", "ans = pc * At / mdot"),
    make("thrust_from_coefficient", R, 1, "Find the thrust of a rocket engine from its thrust coefficient.",
         [P("CF", "thrust coefficient", 1.2, 1.9), P("pc", "chamber pressure", 1.5, 20, "MPa", ("psi",)), P("dt", "throat diameter", 20, 400, "mm", ("inch",), log=True)],
         ["A rocket nozzle with a throat diameter of {dt} works at a chamber pressure of {pc} and a thrust coefficient of {CF}. What is the thrust?", "Thrust coefficient {CF}, chamber pressure {pc}, throat diameter {dt}: find the thrust."],
         "thrust", ("kN", "lbf"), lambda q: q.CF * q.pc * math.pi * q.dt**2 / 4, "F = CF pc At with At = pi dt^2 / 4.", "At = pi * dt ** 2 / 4\nans = CF * pc * At"),
    make("nozzle_exit_velocity", R, 2, "Find the exhaust speed of an ideal rocket nozzle. The universal gas constant is 8.314 J/(mol·K).",
         [P("Tc", "chamber temperature", 1800, 3700, "K"), P("Mw", "molar mass of the gas", 8, 30, "g/mol"), P("gamma", "ratio of specific heats", 1.15, 1.35), P("pc", "chamber pressure", 2, 20, "MPa", ("psi",)), P("pe", "exit pressure", 5, 110, "kPa", ("psi",))],
         ["Hot gas (molar mass {Mw}, gamma = {gamma}) expands isentropically in a rocket nozzle from {pc} and {Tc} to an exit pressure of {pe}. What is the exhaust speed? Universal gas constant 8.314 J/(mol·K).", "Ideal nozzle: Tc = {Tc}, pc = {pc}, pe = {pe}, gamma = {gamma}, molar mass {Mw}, Ru = 8.314 J/(mol·K). Find the exit velocity."],
         "exhaust speed", ("m/s", "km/s", "ft/s"), lambda q: sqrt(2 * n(q.gamma) / (n(q.gamma) - 1) * RU / q.Mw * q.Tc * (1 - n(q.pe / q.pc) ** ((n(q.gamma) - 1) / n(q.gamma)))),
         "Ve = sqrt(2 gamma / (gamma - 1) (Ru / M) Tc (1 - (pe / pc)^((gamma - 1) / gamma))).", "Rg = 8.314 / Mw\ncp = gamma * Rg / (gamma - 1)\nTe = Tc * (pe / pc) ** ((gamma - 1) / gamma)\nans = sqrt(2 * cp * (Tc - Te))"),
    make("stage_delta_v", R, 2, "Find the ideal delta-v of a rocket stage from its mass breakdown.",
         [ISP, P("mp", "propellant mass", 500, 300_000, "kg", ("lb",), log=True), P("ms", "structure mass", lambda c: 0.06 * c["mp"], lambda c: 0.16 * c["mp"], "kg", ("lb",)), P("mpl", "payload mass", lambda c: 0.02 * c["mp"], lambda c: 0.4 * c["mp"], "kg", ("lb",))],
         ["A stage has {mp} of propellant, {ms} of structure and carries a payload of {mpl}. Its specific impulse is {Isp}. What is its ideal delta-v?", "Ideal rocket equation: propellant {mp}, structural mass {ms}, payload {mpl}, Isp = {Isp}. Find the velocity gain."],
         "delta-v", ("m/s", "km/s", "ft/s"), lambda q: q.Isp * G0 * math.log(n((q.mp + q.ms + q.mpl) / (q.ms + q.mpl))), "initial mass is the sum of all three, final mass is structure plus payload; delta-v = Isp g0 ln(mi / mf).", "mi = mp + ms + mpl\nmf = ms + mpl\nans = Isp * g0 * log(mi / mf)"),
    make("solid_propellant_burn_time", R, 2, "Find the burning time of a solid propellant grain at constant pressure. The burn rate follows r = a p^n with p in MPa and r in mm/s.",
         [P("web", "web thickness", 20, 600, "mm", ("inch",)), P("a", "burn rate coefficient a", 2, 9, sig=2), P("nb", "pressure exponent n", 0.2, 0.6, sig=2), P("pc", "chamber pressure", 2, 14, "MPa")],
         ["A solid propellant burns at r = {a} p^{nb}, with r in mm/s and p in MPa. The chamber pressure stays at {pc} and the web is {web} thick. How long does the motor burn?", "Find the burn time of a grain with a web of {web}: burn rate law r = a p^n (r in mm/s, p in MPa) with a = {a}, n = {nb}, chamber pressure {pc}."],
         "burning time", ("s",), lambda q: Q_(q.web.m_as("mm") / (n(q.a) * q.pc.m_as("MPa") ** n(q.nb)), "s"), "burn rate r = a p^n in mm/s with p in MPa; the time is the web thickness over r.", "r = a * (pc / 1e6) ** nb / 1000  # m/s\nans = web / r"),
    make("impulse_from_mass_flow", R, 1, "Find the specific impulse of a rocket engine.",
         [P("Ft", "thrust", 1, 3000, "kN", ("lbf",), log=True), P("mdot", "propellant mass flow", lambda c: 1000 * c["Ft"] / (450 * 9.81), lambda c: 1000 * c["Ft"] / (200 * 9.81), "kg/s", ("lb/s",))],
         ["A rocket engine gives a thrust of {Ft} while it uses {mdot} of propellant. What is its specific impulse?", "Thrust {Ft}, propellant flow {mdot}: find the specific impulse in seconds."],
         "specific impulse", ("s",), lambda q: q.Ft / (q.mdot * G0), "Isp = F / (mdot g0).", "ans = Ft / (mdot * g0)"),
]
TEMPLATES = ENGINES + ROCKETS
