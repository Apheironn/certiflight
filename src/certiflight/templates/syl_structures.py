"""Structures topics of the GATE 2026 Aerospace syllabus: strength of materials, thin-walled sections, vibration.

Column buckling is in the syllabus but left out on purpose: it is the `euler_buckling_tube` test of version 1.
"""

from __future__ import annotations

import math

from ..physics import sqrt
from ..units import G0, Q_
from .worked import P, make

F, W = "strength_of_materials", "vibration"
YOUNG = P("E", "Young's modulus", 45, 210, "GPa", ("ksi",))
SHEAR_G = P("G", "shear modulus", 17, 82, "GPa", ("ksi",))
MM, M = ("inch",), ("ft",)


def n(x) -> float:
    return x.m_as("dimensionless")


def hz(omega):
    return Q_(omega.m_as("1/s") / (2 * math.pi), "Hz")


SX, SY = P("sx", "normal stress sigma_x", 40, 250, "MPa", ("ksi",)), P("sy", "normal stress sigma_y", 5, 200, "MPa", ("ksi",))
TXY = P("txy", "shear stress tau_xy", 10, 150, "MPa", ("ksi",))


def _r(q):
    return sqrt(((q.sx - q.sy) / 2) ** 2 + q.txy**2)


SOLIDS = [
    make("principal_stress", F, 1, "Find the largest principal stress of a plane stress state. Both normal stresses are tensile.", [SX, SY, TXY],
         ["At a point in a skin panel the normal stresses are {sx} and {sy} (both tensile) and the shear stress is {txy}. What is the largest principal stress?", "Plane stress: sigma_x = {sx}, sigma_y = {sy}, tau_xy = {txy}. Find the maximum principal stress."],
         "largest principal stress", ("MPa", "ksi"), lambda q: (q.sx + q.sy) / 2 + _r(q), "Mohr's circle: centre (sx + sy) / 2, radius sqrt(((sx - sy) / 2)^2 + txy^2); add both.",
         "centre = (sx + sy) / 2\nradius = sqrt(((sx - sy) / 2) ** 2 + txy ** 2)\nans = centre + radius"),
    make("in_plane_shear_stress", F, 1, "Find the largest in-plane shear stress of a plane stress state. Both normal stresses are tensile.", [SX, SY, TXY],
         ["A plate carries tensile stresses of {sx} and {sy} at right angles and a shear stress of {txy}. What is the maximum in-plane shear stress?", "Use Mohr's circle for sigma_x = {sx}, sigma_y = {sy}, tau_xy = {txy} and find the maximum in-plane shear stress."],
         "maximum in-plane shear stress", ("MPa", "ksi"), _r, "it equals the radius of Mohr's circle, sqrt(((sx - sy) / 2)^2 + txy^2).", "ans = hypot((sx - sy) / 2, txy)"),
    make("von_mises_stress", F, 1, "Find the von Mises stress of a plane stress state. Both normal stresses are tensile.", [SX, SY, TXY],
         ["Find the von Mises equivalent stress for a plane stress state with sigma_x = {sx}, sigma_y = {sy} (both tensile) and tau_xy = {txy}.", "A panel is loaded by {sx} and {sy} in tension along two perpendicular axes and by a shear stress of {txy}. What is the equivalent stress after von Mises?"],
         "von Mises stress", ("MPa", "ksi"), lambda q: sqrt(q.sx**2 - q.sx * q.sy + q.sy**2 + 3 * q.txy**2), "plane stress: svm = sqrt(sx^2 - sx sy + sy^2 + 3 txy^2).", "ans = sqrt(sx ** 2 - sx * sy + sy ** 2 + 3 * txy ** 2)"),
    make("tresca_safety_factor", F, 2, "Find the safety factor against yielding with the Tresca criterion. Both principal stresses are tensile and the third one is zero.",
         [P("s1", "larger principal stress", 60, 280, "MPa", ("ksi",)), P("s2", "smaller principal stress", 5, lambda c: 0.95 * c["s1"], "MPa", ("ksi",)), P("Sy", "yield strength", lambda c: 1.1 * c["s1"], 700, "MPa", ("ksi",))],
         ["The principal stresses in a thin sheet are {s1} and {s2}, both tensile. The material yields at {Sy} in simple tension. What is the safety factor after Tresca?", "Maximum shear stress criterion: principal stresses {s1}, {s2} and zero, yield strength {Sy}. Find the safety factor against yielding."],
         "safety factor", ("dimensionless",), lambda q: q.Sy / q.s1, "with a zero third principal stress and both others tensile, the largest difference is s1 - 0, so SF = Sy / s1.", "largest = max(s1, s2, 0)\nsmallest = min(s1, s2, 0)\nans = Sy / (largest - smallest)", keep=("s2",)),
    make("plane_stress_strain", F, 1, "Find the normal strain in the x direction for a plane stress state. Both stresses are tensile.",
         [P("sx", "normal stress sigma_x", 80, 300, "MPa", ("ksi",)), P("sy", "normal stress sigma_y", 5, lambda c: 0.9 * c["sx"], "MPa", ("ksi",)), YOUNG, P("nu", "Poisson's ratio", 0.25, 0.35, sig=2)],
         ["A sheet with E = {E} and Poisson's ratio {nu} is stretched by {sx} in the x direction and {sy} in the y direction. What is the strain in the x direction?", "Hooke's law in plane stress: sigma_x = {sx}, sigma_y = {sy}, E = {E}, nu = {nu}. Find epsilon_x."],
         "strain", ("dimensionless",), lambda q: (q.sx - q.nu * q.sy) / q.E, "Hooke's law in plane stress: ex = (sx - nu sy) / E.", "ans = (sx - nu * sy) / E"),
    make("shaft_shear_stress", F, 1, "Find the maximum shear stress in a solid round shaft under torsion.",
         [P("Tq", "torque", 50, 20_000, "N*m", log=True), P("d", "shaft diameter", 15, 150, "mm", MM)],
         ["A solid round shaft of diameter {d} transmits a torque of {Tq}. What is the maximum shear stress?", "Find the shear stress at the surface of a solid circular shaft (diameter {d}) loaded by a torque of {Tq}."],
         "maximum shear stress", ("MPa", "ksi"), lambda q: 16 * q.Tq / (math.pi * q.d**3), "tau = T r / J with J = pi d^4 / 32.", "J = pi * d ** 4 / 32\nans = Tq * (d / 2) / J",
         valid=lambda q: 2 < (16 * q.Tq / (math.pi * q.d**3)).m_as("MPa") < 600),
    make("shaft_twist_angle", F, 2, "Find the angle of twist of a solid round shaft.",
         [P("Tq", "torque", 50, 20_000, "N*m", log=True), P("L", "shaft length", 0.3, 4, "m", M, sig=2), SHEAR_G, P("d", "shaft diameter", 15, 150, "mm", MM)],
         ["A solid shaft, {L} long and {d} in diameter, carries a torque of {Tq}. Its shear modulus is {G}. By what angle does it twist?", "Compute the twist between the ends of a solid circular shaft: torque {Tq}, length {L}, diameter {d}, G = {G}."],
         "angle of twist", ("deg",), lambda q: Q_(n(q.Tq * q.L * 32 / (q.G * math.pi * q.d**4)), "rad"), "phi = T L / (G J) with J = pi d^4 / 32, in radians.", "J = pi * d ** 4 / 32\nans = Tq * L / (G * J)",
         valid=lambda q: 0.05 < math.degrees(n(q.Tq * q.L * 32 / (q.G * math.pi * q.d**4))) < 25),
    make("hollow_shaft_shear_stress", F, 2, "Find the maximum shear stress in a hollow round shaft under torsion.",
         [P("Tq", "torque", 100, 40_000, "N*m", log=True), P("do", "outer diameter", 30, 200, "mm", MM), P("di", "inner diameter", lambda c: 0.4 * c["do"], lambda c: 0.9 * c["do"], "mm", MM)],
         ["A hollow shaft with an outer diameter of {do} and an inner diameter of {di} carries a torque of {Tq}. What is the maximum shear stress?", "Torque {Tq} acts on a tube with do = {do} and di = {di}. Find the shear stress at the outer surface (thick-wall torsion formula)."],
         "maximum shear stress", ("MPa", "ksi"), lambda q: 16 * q.Tq * q.do / (math.pi * (q.do**4 - q.di**4)), "tau = T (do / 2) / J with J = pi (do^4 - di^4) / 32.", "J = pi * (do ** 4 - di ** 4) / 32\nans = Tq * do / 2 / J",
         valid=lambda q: 2 < (16 * q.Tq * q.do / (math.pi * (q.do**4 - q.di**4))).m_as("MPa") < 600),
    make("thin_wall_box_shear_stress", F, 1, "Find the shear stress in a closed thin-walled rectangular box section under torsion (Bredt-Batho). Width and height are measured to the middle of the walls.",
         [P("Tq", "torque", 0.5, 200, "kN*m", log=True), P("b", "box width", 150, 1500, "mm", MM), P("h", "box height", 60, 500, "mm", MM), P("t", "wall thickness", 1, 8, "mm", MM, sig=2)],
         ["A wing box is idealised as a thin-walled rectangle, {b} wide and {h} high (to the middle of the walls), with a uniform wall thickness of {t}. It carries a torque of {Tq}. What is the shear stress in the walls?",
          "Bredt-Batho: torque {Tq}, closed rectangular cell {b} x {h} (midline), wall thickness {t}. Find the shear stress."],
         "shear stress", ("MPa", "ksi"), lambda q: q.Tq / (2 * q.b * q.h * q.t), "the shear flow is T / (2 A) with the enclosed area A = b h; the stress is the shear flow over the thickness.", "shear_flow = Tq / (2 * b * h)\nans = shear_flow / t",
         valid=lambda q: 0.5 < (q.Tq / (2 * q.b * q.h * q.t)).m_as("MPa") < 400),
    make("thin_wall_box_twist_rate", F, 2, "Find the rate of twist (angle per length) of a closed thin-walled rectangular box section of uniform thickness. Width and height are measured to the middle of the walls.",
         [P("Tq", "torque", 0.5, 200, "kN*m", log=True), P("b", "box width", 150, 1500, "mm", MM), P("h", "box height", 60, 500, "mm", MM), P("t", "wall thickness", 1, 8, "mm", MM, sig=2), SHEAR_G],
         ["A closed thin-walled box beam, {b} wide and {h} high (midline) with walls of {t} and a shear modulus of {G}, is twisted by {Tq}. What is the twist per unit length?",
          "Single-cell box in torsion: T = {Tq}, midline {b} x {h}, t = {t} all around, G = {G}. Find the rate of twist."],
         "rate of twist", ("deg/m",), lambda q: Q_((q.Tq * 2 * (q.b + q.h) / (4 * (q.b * q.h) ** 2 * q.G * q.t)).m_as("1/m"), "rad/m"),
         "d(theta)/dz = T s / (4 A^2 G t) with the perimeter s = 2 (b + h) and the enclosed area A = b h.", "A = b * h\ns = 2 * (b + h)\nans = Tq * s / (4 * A ** 2 * G * t)",
         valid=lambda q: 1e-3 < math.degrees((q.Tq * (q.b + q.h) / (2 * (q.b * q.h) ** 2 * q.G * q.t)).m_as("1/m")) < 5),
    make("center_load_deflection", F, 1, "Find the deflection at the middle of a simply supported beam with a point load at midspan.",
         [P("Pl", "point load", 0.2, 60, "kN", ("lbf",), log=True), P("L", "span", 0.8, 8, "m", M, sig=2), YOUNG, P("I", "second moment of area", 10, 9000, "cm**4", log=True)],
         ["A simply supported beam with a span of {L} carries a load of {Pl} at midspan. E = {E}, I = {I}. What is the deflection under the load?", "Find the midspan deflection of a beam on two simple supports: central load {Pl}, span {L}, Young's modulus {E}, second moment of area {I}."],
         "deflection", ("mm", "inch"), lambda q: q.Pl * q.L**3 / (48 * q.E * q.I), "delta = P L^3 / (48 E I).", "ans = Pl * L ** 3 / (48 * E * I)", valid=lambda q: 1e-4 < n(q.Pl * q.L**2 / (48 * q.E * q.I)) < 0.03),
    make("cantilever_uniform_load_deflection", F, 1, "Find the tip deflection of a cantilever beam with a uniformly distributed load.",
         [P("w", "distributed load", 0.1, 30, "kN/m", log=True, sig=2), P("L", "length", 0.5, 6, "m", M, sig=2), YOUNG, P("I", "second moment of area", 10, 9000, "cm**4", log=True)],
         ["A cantilever of length {L} carries a uniform load of {w}. E = {E} and I = {I}. How much does its tip deflect?", "Model a wing as a cantilever, {L} long, with a constant distributed load of {w}, E = {E}, I = {I}. Find the tip deflection."],
         "tip deflection", ("mm", "inch"), lambda q: q.w * q.L**4 / (8 * q.E * q.I), "delta = w L^4 / (8 E I).", "ans = w * L ** 4 / (8 * E * I)", valid=lambda q: 1e-4 < n(q.w * q.L**3 / (8 * q.E * q.I)) < 0.06),
    make("bending_stress", F, 1, "Find the bending stress in a beam section.",
         [P("Mb", "bending moment", 0.5, 300, "kN*m", log=True), P("y", "distance from the neutral axis", 20, 300, "mm", MM), P("I", "second moment of area", 100, 40_000, "cm**4", log=True)],
         ["A beam section with a second moment of area of {I} carries a bending moment of {Mb}. What is the bending stress {y} away from the neutral axis?", "Bending moment {Mb}, I = {I}, distance to the neutral axis {y}: find the normal stress."],
         "bending stress", ("MPa", "ksi"), lambda q: q.Mb * q.y / q.I, "sigma = M y / I.", "ans = Mb * y / I", valid=lambda q: 3 < (q.Mb * q.y / q.I).m_as("MPa") < 700),
    make("rectangular_section_shear", F, 1, "Find the maximum shear stress in a solid rectangular beam section.",
         [P("Vs", "shear force", 1, 200, "kN", ("lbf",), log=True), P("b", "section width", 15, 150, "mm", MM), P("h", "section depth", 30, 400, "mm", MM)],
         ["A solid rectangular beam section, {b} wide and {h} deep, carries a shear force of {Vs}. What is the maximum shear stress?", "Shear force {Vs} on a rectangular section b = {b}, h = {h}. Find the peak transverse shear stress."],
         "maximum shear stress", ("MPa", "ksi"), lambda q: 1.5 * q.Vs / (q.b * q.h), "the parabolic distribution peaks at 1.5 times the average, V / (b h).", "ans = 1.5 * Vs / (b * h)"),
    make("cantilever_strain_energy", F, 2, "Find the bending strain energy of a cantilever with a point load at its tip.",
         [P("Pl", "tip load", 0.1, 20, "kN", ("lbf",), log=True), P("L", "length", 0.4, 5, "m", M, sig=2), YOUNG, P("I", "second moment of area", 10, 5000, "cm**4", log=True)],
         ["How much bending strain energy does a cantilever of length {L} store under a tip load of {Pl}? E = {E}, I = {I}.", "A cantilever beam ({L} long, E = {E}, I = {I}) is loaded by {Pl} at the free end. Find its strain energy in bending."],
         "strain energy", ("J",), lambda q: q.Pl**2 * q.L**3 / (6 * q.E * q.I), "U is the integral of M^2 / (2 E I) with M = P x, which gives P^2 L^3 / (6 E I).", "ans = Pl ** 2 * L ** 3 / (6 * E * I)",
         valid=lambda q: 1e-4 < n(q.Pl * q.L**2 / (3 * q.E * q.I)) < 0.05),
    make("propped_cantilever_reaction", F, 2, "Find the reaction of the simple support of a propped cantilever: one end is clamped, the other rests on a simple support, and a uniform load covers the whole length.",
         [P("w", "distributed load", 0.2, 60, "kN/m", log=True), P("L", "length", 0.8, 9, "m", M, sig=2)],
         ["A beam of length {L} is clamped at one end and rests on a roller at the other. It carries a uniform load of {w}. What is the reaction of the roller?", "Propped cantilever, span {L}, uniformly distributed load {w}: find the force in the simple support."],
         "support reaction", ("kN", "lbf"), lambda q: 3 * q.w * q.L / 8, "the support must cancel the free tip deflection: w L^4 / (8 E I) = R L^3 / (3 E I), so R = 3 w L / 8.", "ans = 3 * w * L / 8"),
    make("spherical_vessel_stress", F, 1, "Find the membrane stress in a thin-walled spherical pressure vessel.",
         [P("p", "internal gauge pressure", 0.1, 8, "MPa", ("psi",), log=True), P("r", "radius", 0.1, 2, "m", M, sig=2), P("t", "wall thickness", lambda c: 4 * c["r"], lambda c: 30 * c["r"], "mm", MM, sig=2)],
         ["A thin-walled spherical tank of radius {r} and wall thickness {t} holds a gauge pressure of {p}. What is the membrane stress in the wall?", "Find the wall stress of a spherical helium bottle: radius {r}, wall {t}, internal gauge pressure {p}. Use thin-wall theory."],
         "membrane stress", ("MPa", "ksi"), lambda q: q.p * q.r / (2 * q.t), "force balance on a half sphere: sigma = p r / (2 t).", "ans = p * r / (2 * t)", valid=lambda q: (q.p * q.r / (2 * q.t)).m_as("MPa") < 900),
    make("two_bar_truss_force", F, 1, "A weight hangs from the joint of two equal bars that make the same angle with the horizontal. Find the force in each bar.",
         [P("Wt", "weight", 0.5, 200, "kN", ("lbf",), log=True), P("th", "angle of each bar to the horizontal", 12, 75, "deg", sig=2)],
         ["Two identical bars meet at a joint, each at {th} to the horizontal, and carry a hanging weight of {Wt}. What is the force in each bar?", "A symmetric two-bar truss supports {Wt} at its joint. Both bars are inclined at {th} to the horizontal. Find the bar force."],
         "bar force", ("kN", "lbf"), lambda q: q.Wt / (2 * math.sin(q.th.m_as("rad"))), "vertical balance of the joint: 2 F sin(theta) = W.", "ans = Wt / (2 * sin(th))"),
    make("composite_bar_stress", F, 2, "Two bars of equal length are joined at both ends and share an axial load. Find the stress in the first bar.",
         [P("Pl", "axial load", 5, 500, "kN", ("lbf",), log=True), P("A1", "area of the first bar", 100, 3000, "mm**2", log=True), P("E1", "Young's modulus of the first bar", 60, 210, "GPa", ("ksi",)),
          P("A2", "area of the second bar", 100, 3000, "mm**2", log=True), P("E2", "Young's modulus of the second bar", 40, 210, "GPa", ("ksi",))],
         ["A rod (area {A1}, E = {E1}) sits inside a tube of the same length (area {A2}, E = {E2}). Rigid end plates make both carry an axial load of {Pl} together. What is the stress in the rod?",
          "Two parallel members of equal length share {Pl}: member 1 has A = {A1} and E = {E1}, member 2 has A = {A2} and E = {E2}. Find the stress in member 1."],
         "stress in the first bar", ("MPa", "ksi"), lambda q: q.Pl * q.E1 / (q.A1 * q.E1 + q.A2 * q.E2), "equal strain in both: eps = P / (A1 E1 + A2 E2); the stress is E1 eps.", "strain = Pl / (A1 * E1 + A2 * E2)\nans = E1 * strain",
         valid=lambda q: 3 < (q.Pl * q.E1 / (q.A1 * q.E1 + q.A2 * q.E2)).m_as("MPa") < 800),
]

K = P("k", "spring stiffness", 0.5, 2000, "kN/m", ("N/mm",), log=True)
MV = P("m", "mass", 0.5, 800, "kg", ("lb",), log=True)
OK = 0.3, 300


def _okf(q) -> bool:
    return OK[0] < hz(sqrt(q.k / q.m)).m < OK[1]


VIBRATION = [
    make("natural_frequency", W, 1, "Find the natural frequency of an undamped spring-mass system in cycles per second.", [K, MV],
         ["A mass of {m} is mounted on a spring with a stiffness of {k}. What is its natural frequency in cycles per second?", "An instrument box of {m} sits on mounts with a total stiffness of {k}. Find its undamped natural frequency (in Hz, not rad/s)."],
         "natural frequency", ("Hz",), lambda q: hz(sqrt(q.k / q.m)), "omega = sqrt(k / m) in rad/s; f = omega / (2 pi).", "ans = sqrt(k / m) / (2 * pi)", valid=_okf),
    make("damped_frequency", W, 2, "Find the frequency of the damped free vibration of a spring-mass-damper system in cycles per second.",
         [K, MV, P("c", "damping coefficient", lambda q: 0.15 * 2 * math.sqrt(1e3 * q["k"] * q["m"]), lambda q: 0.8 * 2 * math.sqrt(1e3 * q["k"] * q["m"]), "N*s/m")],
         ["A system with mass {m}, stiffness {k} and a viscous damper of {c} vibrates freely. What is its damped frequency in cycles per second?", "Spring-mass-damper: m = {m}, k = {k}, c = {c}. Find the damped natural frequency in Hz."],
         "damped frequency", ("Hz",), lambda q: hz(sqrt(q.k / q.m - (q.c / (2 * q.m)) ** 2)), "omega_n = sqrt(k / m), zeta = c / (2 sqrt(k m)), omega_d = omega_n sqrt(1 - zeta^2).", "wn = sqrt(k / m)\nzeta = c / (2 * sqrt(k * m))\nans = wn * sqrt(1 - zeta ** 2) / (2 * pi)", valid=_okf),
    make("damping_ratio", W, 1, "Find the damping ratio of a spring-mass-damper system.",
         [K, MV, P("c", "damping coefficient", lambda q: 0.02 * 2 * math.sqrt(1e3 * q["k"] * q["m"]), lambda q: 1.5 * 2 * math.sqrt(1e3 * q["k"] * q["m"]), "N*s/m", log=True)],
         ["What is the damping ratio of a system with mass {m}, spring stiffness {k} and damping coefficient {c}?", "A landing gear is modelled with m = {m}, k = {k} and a viscous damper c = {c}. Find the ratio of actual to critical damping."],
         "damping ratio", ("dimensionless",), lambda q: q.c / (2 * sqrt(q.k * q.m)), "critical damping is 2 sqrt(k m); zeta = c / cc.", "ans = c / (2 * sqrt(k * m))", valid=_okf),
    make("logarithmic_decrement", W, 2, "Find the damping ratio of a freely vibrating system from the decay of its amplitude.",
         [P("x0", "first amplitude", 5, 60, "mm", MM), P("xn", "later amplitude", lambda c: 0.1 * c["x0"], lambda c: 0.8 * c["x0"], "mm", MM), P("N", "number of full cycles between them", 1, 12, integer=True)],
         ["In a free vibration test the amplitude falls from {x0} to {xn} within {N} full cycles. What is the damping ratio?", "Logarithmic decrement: amplitude {x0} at the start, {xn} after {N} cycles. Find zeta."],
         "damping ratio", ("dimensionless",), lambda q: Q_((lambda d: d / math.sqrt(4 * math.pi**2 + d**2))(math.log(n(q.x0 / q.xn)) / n(q.N)), "dimensionless"),
         "delta = ln(x0 / xn) / N and zeta = delta / sqrt(4 pi^2 + delta^2).", "delta = log(x0 / xn) / N\nans = delta / sqrt(4 * pi ** 2 + delta ** 2)", valid=lambda q: n(q.xn / q.x0) < 0.9),
    make("forced_vibration_amplitude", W, 2, "Find the steady-state amplitude of a damped spring-mass system under a harmonic force.",
         [K, MV, P("c", "damping coefficient", lambda q: 0.05 * 2 * math.sqrt(1e3 * q["k"] * q["m"]), lambda q: 0.5 * 2 * math.sqrt(1e3 * q["k"] * q["m"]), "N*s/m"),
          P("F0", "force amplitude", 10, 3000, "N", ("lbf",), log=True), P("f", "excitation frequency", lambda q: 0.4 * math.sqrt(1e3 * q["k"] / q["m"]) / 6.2832, lambda q: 2 * math.sqrt(1e3 * q["k"] / q["m"]) / 6.2832, "Hz")],
         ["A machine of mass {m} on supports with stiffness {k} and damping {c} is excited by a harmonic force of amplitude {F0} at {f} (cycles per second). What is the amplitude of the steady vibration?",
          "Forced vibration: m = {m}, k = {k}, c = {c}, force amplitude {F0}, excitation frequency {f}. Find the steady-state displacement amplitude."],
         "amplitude", ("mm", "inch"), lambda q: q.F0 / sqrt((q.k - q.m * Q_(2 * math.pi * q.f.m_as("Hz"), "1/s") ** 2) ** 2 + (q.c * Q_(2 * math.pi * q.f.m_as("Hz"), "1/s")) ** 2),
         "omega = 2 pi f; X = F0 / sqrt((k - m omega^2)^2 + (c omega)^2).", "w = 2 * pi * f\nans = F0 / sqrt((k - m * w ** 2) ** 2 + (c * w) ** 2)", valid=_okf),
    make("frequency_from_static_deflection", W, 1, "Find the natural frequency, in cycles per second, of a mass on a spring from the static deflection under its own weight.",
         [P("dst", "static deflection", 0.1, 80, "mm", MM, log=True)],
         ["An engine sinks by {dst} on its elastic mounts under its own weight. What is its vertical natural frequency in cycles per second?", "The static deflection of a spring-mass system is {dst}. Find its natural frequency in Hz."],
         "natural frequency", ("Hz",), lambda q: hz(sqrt(G0 / q.dst)), "k = m g / delta, so omega = sqrt(g / delta); f = omega / (2 pi).", "ans = sqrt(g0 / dst) / (2 * pi)"),
    make("springs_in_series_frequency", W, 2, "Find the natural frequency, in cycles per second, of a mass that hangs on two springs in series.",
         [P("k1", "stiffness of the first spring", 0.5, 500, "kN/m", ("N/mm",), log=True), P("k2", "stiffness of the second spring", lambda c: 0.3 * c["k1"], lambda c: 3 * c["k1"], "kN/m", ("N/mm",)), P("m", "mass", 0.5, 400, "kg", ("lb",), log=True)],
         ["A mass of {m} hangs on two springs connected in series, with stiffnesses of {k1} and {k2}. What is its natural frequency in cycles per second?", "Two springs ({k1} and {k2}) are joined end to end and carry a mass of {m}. Find the natural frequency in Hz."],
         "natural frequency", ("Hz",), lambda q: hz(sqrt(1 / (1 / q.k1 + 1 / q.k2) / q.m)), "in series 1 / k = 1 / k1 + 1 / k2; f = sqrt(k / m) / (2 pi).", "k = k1 * k2 / (k1 + k2)\nans = sqrt(k / m) / (2 * pi)"),
    make("two_mass_higher_frequency", W, 2, "Two equal masses are each tied to a wall by a spring, and to each other by a coupling spring. Find the higher natural frequency in cycles per second.",
         [P("k", "stiffness of each wall spring", 0.5, 500, "kN/m", ("N/mm",), log=True), P("kc", "stiffness of the coupling spring", lambda c: 0.2 * c["k"], lambda c: 3 * c["k"], "kN/m", ("N/mm",)), P("m", "each mass", 0.5, 400, "kg", ("lb",), log=True)],
         ["Two masses of {m} each are connected to rigid walls by springs of {k} and to each other by a spring of {kc}. What is the higher natural frequency, in cycles per second?", "Symmetric two-degree-of-freedom system wall-{k}-mass-{kc}-mass-{k}-wall with both masses equal to {m}. Find the second natural frequency in Hz."],
         "higher natural frequency", ("Hz",), lambda q: hz(sqrt((q.k + 2 * q.kc) / q.m)), "when the masses move against each other the coupling spring acts twice: omega^2 = (k + 2 kc) / m.", "ans = sqrt((k + 2 * kc) / m) / (2 * pi)"),
    make("cantilever_beam_frequency", W, 2, "Find the first bending natural frequency of a uniform cantilever beam in cycles per second. The first root is beta L = 1.8751.",
         [YOUNG, P("I", "second moment of area", 0.5, 3000, "cm**4", log=True), P("mu_l", "mass per unit length", 0.5, 80, "kg/m", log=True), P("L", "length", 0.5, 8, "m", M, sig=2)],
         ["A uniform cantilever beam is {L} long, has a mass of {mu_l} per unit length, E = {E} and I = {I}. What is its first bending frequency in cycles per second? Use beta L = 1.8751.", "Find the fundamental bending frequency (Hz) of a uniform cantilever: L = {L}, E = {E}, I = {I}, mass per length {mu_l}, beta_1 L = 1.8751."],
         "first bending frequency", ("Hz",), lambda q: hz(1.8751**2 * sqrt(q.E * q.I / (q.mu_l * q.L**4))), "omega_1 = 1.8751^2 sqrt(E I / (mu L^4)); f = omega / (2 pi).", "ans = 1.8751 ** 2 * sqrt(E * I / (mu_l * L ** 4)) / (2 * pi)",
         valid=lambda q: 0.5 < hz(1.8751**2 * sqrt(q.E * q.I / (q.mu_l * q.L**4))).m < 500),
    make("transmissibility", W, 2, "Find the force transmissibility of a damped spring mount.",
         [P("fn", "natural frequency", 2, 40, "Hz"), P("f", "excitation frequency", lambda c: 0.3 * c["fn"], lambda c: 5 * c["fn"], "Hz"), P("zeta", "damping ratio", 0.02, 0.5, sig=2)],
         ["A mount with a natural frequency of {fn} and a damping ratio of {zeta} is excited at {f}. What fraction of the force amplitude reaches the foundation?", "Vibration isolation: excitation {f}, natural frequency {fn}, damping ratio {zeta}. Find the transmissibility."],
         "transmissibility", ("dimensionless",), lambda q: Q_((lambda r, z: math.sqrt((1 + (2 * z * r) ** 2) / ((1 - r**2) ** 2 + (2 * z * r) ** 2)))(n(q.f / q.fn), n(q.zeta)), "dimensionless"),
         "with r = f / fn: TR = sqrt((1 + (2 zeta r)^2) / ((1 - r^2)^2 + (2 zeta r)^2)).", "r = f / fn\na = (2 * zeta * r) ** 2\nans = sqrt((1 + a) / ((1 - r ** 2) ** 2 + a))"),
]
TEMPLATES = SOLIDS + VIBRATION
