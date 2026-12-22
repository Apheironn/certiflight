from __future__ import annotations

from ..physics import PI
from .base import Param, Template

YOUNG = Param("E", 68, 210, "GPa", ("ksi",), sig=3)


def _rod_stress_mpa(q) -> float:
    return (q.F / (PI * q.d**2 / 4)).m_as("MPa")


def _cantilever(q):
    inertia = q.b * q.h**3 / 12
    return q.P * q.L**3 / (3 * q.E * inertia)


def _ss_beam_stress(q):
    moment = q.w * q.L**2 / 8
    return moment * (q.h / 2) / (q.b * q.h**3 / 12)


TEMPLATES = [
    Template(
        id="rod_elongation",
        family="structures",
        difficulty=2,
        params=(
            Param("F", 1, 200, "kN", ("lbf",), sig=3, log=True),
            Param("d", 5, 50, "mm", ("inch",), sig=2),
            Param("L", 0.2, 3, "m", ("ft",), sig=2),
            YOUNG,
        ),
        phrasings=(
            "A solid circular rod of diameter {d} and length {L} carries an axial tensile load of {F}. Its Young's modulus is {E}. Assuming linear elastic behaviour, how much does it elongate?",
            "Compute the elastic elongation of a {L} long round bar, diameter {d}, E = {E}, under an axial force of {F}.",
            "An actuator rod (solid, diameter {d}, length {L}, modulus {E}) is loaded in tension by {F}. Find the change in length.",
        ),
        answer_name="elongation",
        answer_units=("mm", "inch"),
        solve=lambda q: q.F * q.L / ((PI * q.d**2 / 4) * q.E),
        valid=lambda q: _rod_stress_mpa(q) < 1200,
    ),
    Template(
        id="cantilever_tip_deflection",
        family="structures",
        difficulty=2,
        params=(
            Param("P", 0.1, 10, "kN", ("lbf",), sig=2, log=True),
            Param("L", 0.3, 3, "m", ("ft",), sig=2),
            Param("b", 10, 100, "mm", ("inch",), sig=2),
            Param("h", 10, 200, "mm", ("inch",), sig=2),
            YOUNG,
        ),
        phrasings=(
            "A cantilever beam of length {L} has a solid rectangular cross-section {b} wide and {h} deep (bending about the axis parallel to the width). It is made of a material with E = {E} and carries a point load of {P} at its free end. What is the tip deflection?",
            "Find the free-end deflection of a cantilever (length {L}, rectangular section width {b}, depth {h}, Young's modulus {E}) loaded by {P} at the tip. Use Euler-Bernoulli beam theory.",
            "A bracket is modelled as a cantilever of length {L} with a {b} x {h} rectangular section (b x h, h is the depth in the load direction) and E = {E}. A tip load of {P} is applied. Compute the tip deflection.",
        ),
        answer_name="tip deflection",
        answer_units=("mm", "inch"),
        solve=_cantilever,
        valid=lambda q: (_cantilever(q) / q.L).m_as("dimensionless") < 0.05,
    ),
    Template(
        id="simply_supported_bending_stress",
        family="structures",
        difficulty=2,
        params=(
            Param("w", 1, 50, "kN/m", ("lbf/inch",), sig=2, log=True),
            Param("L", 1, 6, "m", ("ft",), sig=2),
            Param("b", 20, 200, "mm", ("inch",), sig=2),
            Param("h", 50, 400, "mm", ("inch",), sig=2),
        ),
        phrasings=(
            "A simply supported beam with a span of {L} carries a uniformly distributed load of {w}. Its solid rectangular section is {b} wide and {h} deep. What is the maximum bending stress?",
            "Compute the peak bending stress in a simply supported rectangular beam (width {b}, depth {h}, span {L}) under a uniform load of {w}.",
            "A floor beam spans {L} between simple supports and carries {w} uniformly. The section is a solid rectangle, b = {b}, h = {h}. Find the maximum normal stress due to bending.",
        ),
        answer_name="maximum bending stress",
        answer_units=("MPa", "ksi"),
        solve=_ss_beam_stress,
        valid=lambda q: _ss_beam_stress(q).m_as("MPa") < 1500,
    ),
    Template(
        id="thermal_stress",
        family="structures",
        difficulty=1,
        params=(
            YOUNG,
            Param("alpha", 8e-6, 24e-6, "1/K", sig=3),
            Param("dT", 20, 150, "K", sig=2),
        ),
        phrasings=(
            "A bar fixed rigidly at both ends has a Young's modulus of {E} and a coefficient of thermal expansion of {alpha}. It is heated uniformly by {dT}. What is the magnitude of the resulting thermal stress?",
            "Compute the thermal stress in a fully constrained member with E = {E}, alpha = {alpha}, subjected to a uniform temperature change of {dT}.",
            "A fully restrained strut (E = {E}, alpha = {alpha}) experiences a temperature rise of {dT}. Find the magnitude of the axial stress that develops.",
        ),
        answer_name="thermal stress",
        answer_units=("MPa", "ksi"),
        solve=lambda q: q.E * q.alpha * q.dT,
    ),
    Template(
        id="bolt_shear_stress",
        family="structures",
        difficulty=1,
        params=(
            Param("F", 1, 100, "kN", ("lbf",), sig=3, log=True),
            Param("n", 1, 8, "dimensionless", integer=True),
            Param("d", 4, 20, "mm", ("inch",), sig=2),
        ),
        phrasings=(
            "A lap joint transfers a load of {F} through {n} identical bolts in single shear, each with a shank diameter of {d}. Assuming the load is shared equally, what is the average shear stress in each bolt?",
            "Find the average shear stress in each of {n} bolts (diameter {d}, single shear, equal load sharing) carrying a total load of {F}.",
            "A total shear force of {F} is carried by {n} fasteners of diameter {d} in single shear. Compute the average shear stress per fastener.",
        ),
        answer_name="average shear stress",
        answer_units=("MPa", "ksi"),
        solve=lambda q: q.F / (q.n * PI * q.d**2 / 4),
    ),
    Template(
        id="thin_wall_hoop_stress",
        family="structures",
        difficulty=1,
        params=(
            Param("p", 50, 3000, "kPa", ("psi",), sig=3, log=True),
            Param("r", 0.1, 3, "m", ("ft",), sig=2),
            Param("t", 1, 20, "mm", ("inch",), sig=2),
        ),
        phrasings=(
            "A thin-walled cylindrical pressure vessel with a radius of {r} and wall thickness {t} holds an internal gauge pressure of {p}. What is the hoop stress?",
            "Compute the circumferential (hoop) stress in a thin cylindrical tank: radius {r}, wall thickness {t}, internal gauge pressure {p}.",
            "A cylindrical tank of radius {r} with {t} walls is pressurised to {p} (gauge). Using thin-wall theory, find the hoop stress.",
        ),
        answer_name="hoop stress",
        answer_units=("MPa", "ksi"),
        solve=lambda q: q.p * q.r / q.t,
        valid=lambda q: (q.r / q.t).m_as("dimensionless") > 20,
    ),
]
