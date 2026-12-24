"""Composed problems: single skills chained through the physical quantity they share.

    python -m certiflight.compose --out data/v1
    python -m certiflight.compose --preview 1

Every skill is one training template (same formula, same units). A *shape* says which inputs of the last skill are not
given but come from another skill, for example `level_turn_radius(V=mach_to_tas)`: Mach number and altitude give the
airspeed, the airspeed gives the turn radius. An edge is a pair "producer > consumer". Shapes are enumerated from the
rules below, not written by hand; an input can only be produced by a skill whose output is the same physical quantity.

Splits
  train_comp      two skills, trained edges
  val_comp        two skills, trained edges, fresh samples
  test_comp_new   two skills, HELDOUT_EDGES only: every skill was trained, the pair was not
  test_comp_deep  three or four skills; tag `deep_trained_edges` if every pair was trained, else `deep_new_edges`

The composition templates of `test_ood` (cabin pressure > hoop stress, bank angle > stall speed, Mach > Breguet range)
are not reachable from these rules, so that split stays untouched by training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from . import __version__
from .generate import _qhash, _seed
from .physics import isa_density
from .templates import TRAIN_TEMPLATES
from .templates.aerodynamics import MASS, WING_AREA
from .templates.base import Param, SamplingError, _sample_value
from .templates.performance import BANK, FUEL_JET, LD_JET, M0_JET, TSFC, _fuel_ok
from .templates.propulsion import ISP, M0_ROCKET
from .templates.structures import YOUNG
from .units import G0, Q_, display_unit, fmt_sig, render_quantity

RTOL = 0.02  # as for the composition templates of test_ood: several steps, each with its own rounding


def _solve(template_id: str, **values: Any) -> Any:
    return TRAIN_TEMPLATES[template_id].solve(SimpleNamespace(**values))


@dataclass(frozen=True)
class Skill:
    """One training template as a node: `inputs` are scene variables, `call` computes the output from them."""

    template: str
    inputs: tuple[str, ...]
    call: Callable[[dict[str, Any]], Any]
    # which skills may produce which input, instead of the value being given
    producers: dict[str, tuple[str, ...]] = field(default_factory=dict)


def _sk(template: str, inputs: str, producers: dict[str, tuple[str, ...]] | None = None,
        call: Callable[[dict[str, Any]], Any] | None = None) -> Skill:
    names = tuple(inputs.split())
    return Skill(template, names, call or (lambda q: _solve(template, **{n: q[n] for n in names})), producers or {})


SKILLS: dict[str, Skill] = {
    # producers only
    "isa_density": _sk("isa_density", "h"),
    "mach_to_tas": _sk("mach_to_tas", "h M"),
    "stall_speed": _sk("stall_speed", "m S h CLmax k",  # flown at k times the stall speed
                       call=lambda q: q["k"] * _solve("stall_speed", m=q["m"], S=q["S"], h=q["h"], CLmax=q["CLmax"])),
    "max_lift_to_drag": _sk("max_lift_to_drag", "AR e CD0"),
    # producers and consumers
    "dynamic_pressure": _sk("dynamic_pressure", "rho V", {"rho": ("isa_density",), "V": ("mach_to_tas", "stall_speed")}),
    "drag_level_flight": _sk("drag_level_flight", "rho m S V AR e CD0",
                             {"rho": ("isa_density",), "V": ("mach_to_tas", "stall_speed")}),
    # consumers
    "lift_coefficient_cruise": _sk("lift_coefficient_cruise", "m S h V", {"V": ("mach_to_tas",)}),
    "reynolds_number": _sk("reynolds_number", "h V c", {"V": ("mach_to_tas", "stall_speed")}),
    "level_turn_radius": _sk("level_turn_radius", "V phi", {"V": ("mach_to_tas", "stall_speed")}),
    "level_turn_rate": _sk("level_turn_rate", "V phi", {"V": ("mach_to_tas", "stall_speed")}),
    "rate_of_climb": _sk("rate_of_climb", "m V D T",
                         {"V": ("mach_to_tas", "stall_speed"), "D": ("drag_level_flight", "max_lift_to_drag")}),
    "glide_range": _sk("glide_range", "height LD", {"LD": ("max_lift_to_drag",)},
                       call=lambda q: _solve("glide_range", h=q["height"], LD=q["LD"])),
    "breguet_jet_range": _sk("breguet_jet_range", "V TSFC LD m0 mf", {"LD": ("max_lift_to_drag",)},
                             call=lambda q: _solve("breguet_jet_range", V=q["V"], c=q["TSFC"], LD=q["LD"], m0=q["m0"], mf=q["mf"])),
    "breguet_prop_range": _sk("breguet_prop_range", "eta bsfc LD m0 mf", {"LD": ("max_lift_to_drag",)}),
    "jet_endurance": _sk("jet_endurance", "TSFC LD m0 mf", {"LD": ("max_lift_to_drag",)},
                         call=lambda q: _solve("jet_endurance", c=q["TSFC"], LD=q["LD"], m0=q["m0"], mf=q["mf"])),
    "rod_elongation": _sk("rod_elongation", "F d L E", {"F": ("dynamic_pressure",)}),
    "cantilever_tip_deflection": _sk("cantilever_tip_deflection", "F L b hb E", {"F": ("dynamic_pressure",)},
                                     call=lambda q: _solve("cantilever_tip_deflection", P=q["F"], L=q["L"], b=q["b"], h=q["hb"], E=q["E"])),
    "bolt_shear_stress": _sk("bolt_shear_stress", "F n d", {"F": ("dynamic_pressure",)}),
}
# Rocket problems reuse the same skill several times, so they are listed as burns instead of a rule tree.
ROCKET_SHAPES = {
    "propellant_for_delta_v(m0=propellant_for_delta_v)": ("propellant_for_delta_v>propellant_for_delta_v",),
    "rocket_delta_v(m0=propellant_for_delta_v)": ("propellant_for_delta_v>rocket_delta_v",),
    "propellant_for_delta_v(dv=rocket_delta_v)": ("rocket_delta_v>propellant_for_delta_v",),
    "propellant_for_delta_v(m0=propellant_for_delta_v(m0=propellant_for_delta_v))":
        ("propellant_for_delta_v>propellant_for_delta_v",) * 2,
    "rocket_delta_v(m0=propellant_for_delta_v(m0=propellant_for_delta_v))":
        ("propellant_for_delta_v>propellant_for_delta_v", "propellant_for_delta_v>rocket_delta_v"),
}

# A third of the two-skill pairs. Fixed before any training. Every skill in them is trained on its own (data/v0).
HELDOUT_EDGES = frozenset({
    "mach_to_tas>level_turn_rate",
    "mach_to_tas>reynolds_number",
    "stall_speed>level_turn_radius",
    "max_lift_to_drag>jet_endurance",
    "max_lift_to_drag>breguet_prop_range",
    "dynamic_pressure>bolt_shear_stress",
    "propellant_for_delta_v>rocket_delta_v",
})


@dataclass(frozen=True)
class Shape:
    skill: str
    derived: tuple[tuple[str, Shape], ...] = ()  # (input name, shape that produces it)

    @property
    def id(self) -> str:
        inner = ",".join(f"{var}={s.id}" for var, s in self.derived)
        return self.skill + (f"({inner})" if inner else "")

    @property
    def edges(self) -> tuple[str, ...]:
        return tuple(e for _, s in self.derived for e in (f"{s.skill}>{self.skill}", *s.edges))

    @property
    def steps(self) -> int:
        return 1 + sum(s.steps for _, s in self.derived)

    def sources(self) -> dict[str, str]:
        """Which skill produces each derived variable, over the whole tree."""
        out: dict[str, str] = {}
        for var, s in self.derived:
            out[var] = s.skill
            out.update(s.sources())
        return out

    def leaves(self) -> set[str]:
        derived = dict(self.derived)
        own = {v for v in SKILLS[self.skill].inputs if v not in derived}
        return own.union(*(s.leaves() for s in derived.values()))


def _expand(skill: str) -> Iterator[Shape]:
    options: list[tuple[tuple[str, Shape], ...]] = [()]
    for var, producers in SKILLS[skill].producers.items():
        options = [o + extra for o in options
                   for extra in [(), *(((var, s),) for p in producers for s in _expand(p))]]
    for o in options:
        yield Shape(skill, o)


def _consistent(s: Shape) -> bool:
    """One value per physical quantity: no quantity both given and derived, no speed that contradicts the altitude."""
    src, leaves = s.sources(), s.leaves()
    if leaves & set(src):
        return False
    speeds = {p for v, p in _all_sources(s) if v == "V"}
    if len(speeds) > 1:
        return False
    if "h" in leaves and "rho" in leaves:  # altitude and density would both be given
        return False
    if src.get("D") == "max_lift_to_drag" and "S" in leaves:  # speed and wing area already fix the lift-to-drag ratio
        return False
    return not (s.skill == "breguet_jet_range" and "V" in src)  # the Mach > Breguet chain belongs to test_ood


def _all_sources(s: Shape) -> list[tuple[str, str]]:
    return [x for var, sub in s.derived for x in [(var, sub.skill), *_all_sources(sub)]]


def all_shapes(max_steps: int = 4) -> dict[str, Shape]:
    out = {}
    for skill in SKILLS:
        for s in _expand(skill):
            if 2 <= _unique_steps(s) <= max_steps and _consistent(s):
                out[s.id] = s
    return dict(sorted(out.items()))


def _unique_steps(s: Shape) -> int:
    """Skills needed when a shared intermediate (the airspeed used in two places) is computed once."""
    return 1 + len(set(_all_sources(s)))


# ---------------------------------------------------------------- sampling

SPEED = Param("V", 40, 250, "m/s", ("kt",), sig=3)
LEAVES: dict[str, Param] = {p.name: p for p in (
    MASS, WING_AREA, BANK, YOUNG, SPEED,
    Param("h", 0, 12_000, "m", ("ft",), sig=3),
    Param("rho", 0.35, 1.225, "kg/m**3", ("slug/ft**3",), sig=3),
    Param("M", 0.3, 0.85, "dimensionless", sig=2),
    Param("CLmax", 1.3, 2.8, "dimensionless", sig=2),
    Param("k", 1.2, 2.0, "dimensionless", sig=2),
    Param("AR", 6, 12, "dimensionless", sig=3),
    Param("e", 0.7, 0.9, "dimensionless", sig=2),
    Param("CD0", 0.015, 0.035, "dimensionless", sig=2),
    Param("c", 0.5, 8, "m", ("ft",), sig=2),
    Param("T", lambda c: 1.15 * c["D"], lambda c: 2.5 * c["D"], "kN", ("lbf",), sig=3),
    Param("height", 500, 12_000, "m", ("ft",), sig=3),
    Param("TSFC", TSFC.lo, TSFC.hi, TSFC.unit, TSFC.alt_units, sig=3),
    LD_JET, M0_JET, FUEL_JET,
    Param("eta", 0.75, 0.88, "dimensionless", sig=2),
    Param("bsfc", 0.2, 0.32, "kg/(kW*h)", ("lb/(hp*h)",), sig=3),
    Param("A", 0.05, 2, "m**2", ("ft**2",), sig=2, log=True),
    Param("d", 4, 30, "mm", ("inch",), sig=2),
    Param("L", 0.2, 2, "m", ("ft",), sig=2),
    Param("n", 2, 8, "dimensionless", integer=True),
    Param("b", 10, 100, "mm", ("inch",), sig=2),
    Param("hb", 10, 150, "mm", ("inch",), sig=2),
)}
PROP_MASS = {"m0": Param("m0", 1_000, 30_000, "kg", ("lb",), sig=3, log=True),
             "mf": Param("mf", lambda c: 0.05 * c["m0"], lambda c: 0.3 * c["m0"], "kg", ("lb",), sig=3)}
JET_SPEED = Param("V", 200, 260, "m/s", ("kt", "km/h"), sig=3)
STALL_ALT = Param("h", 0, 3_000, "m", ("ft",), sig=2)
CANONICAL = {"V": "m/s", "rho": "kg/m**3", "D": "kN", "F": "kN", "LD": "dimensionless"}
# plausibility limits on computed values, in canonical units
LIMITS = {"V": (25, 300), "F": (0.05, 200), "LD": (8, 40)}


class _Draw:
    """Samples values the way `templates.base.instantiate` does: the answer uses the numbers exactly as displayed."""

    def __init__(self, rng: random.Random, mixed: bool, alt_prob: float = 0.5):
        self.rng, self.mixed, self.alt_prob = rng, mixed, alt_prob
        self.ctx: dict[str, float] = {}
        self.values: dict[str, Any] = {}
        self.given: dict[str, dict[str, Any]] = {}
        self.converted = False

    def leaf(self, p: Param, name: str | None = None) -> None:
        name = name or p.name
        x = _sample_value(p, self.rng, self.ctx)
        unit = p.unit
        if self.mixed and p.alt_units and self.rng.random() < self.alt_prob:
            unit = self.rng.choice(p.alt_units)
        mag = Q_(x, p.unit).to(unit).magnitude
        text = str(int(round(mag))) if p.integer else fmt_sig(mag, p.sig)
        q = Q_(float(text), unit)
        self.values[name] = q
        self.ctx[name] = q.to(p.unit).magnitude
        self.given[name] = {"value": float(text), "unit": unit, "text": render_quantity(text, unit)}
        self.converted |= unit != p.unit

    def derived(self, name: str, q: Any) -> None:
        mag = q.to(CANONICAL[name]).magnitude
        lo, hi = LIMITS.get(name, (-math.inf, math.inf))
        if not lo <= mag <= hi:
            raise ValueError(f"{name} out of range")
        self.values[name], self.ctx[name] = q, mag


def _evaluate(shape: Shape, draw: _Draw) -> Any:
    """Sample the leaves of `shape`, compute what it derives, and return its output."""
    skill = SKILLS[shape.skill]
    derived = dict(shape.derived)
    # derived inputs first: thrust is sampled relative to the drag
    for var in sorted(skill.inputs, key=lambda v: (v == "T", v not in derived, skill.inputs.index(v))):
        if var in draw.values:
            continue
        if var in derived:
            out = _evaluate(derived[var], draw)
            if var == "D" and derived[var].skill == "max_lift_to_drag":
                if "m" not in draw.values:
                    draw.leaf(LEAVES["m"])
                out = draw.values["m"] * G0 / out  # level flight: drag = weight / (L/D)
            if var == "F":
                draw.leaf(LEAVES["A"])
                out = out * draw.values["A"]
            draw.derived(var, out)
        else:
            if var in ("D", "F"):
                raise AssertionError(f"{shape.id}: {var} must be derived")
            if var in PROP_MASS and shape.skill == "breguet_prop_range":
                draw.leaf(PROP_MASS[var])
            elif var == "V" and shape.skill == "breguet_jet_range":
                draw.leaf(JET_SPEED)
            elif var == "h" and shape.skill == "stall_speed":
                draw.leaf(STALL_ALT)
            else:
                draw.leaf(LEAVES[var])
    return skill.call(draw.values)


def _plausible(shape: Shape, v: dict[str, Any], answer: Any) -> bool:
    if {"m", "S", "V"} <= set(v) and ("rho" in v or "h" in v):
        rho = v.get("rho") if "rho" in v else isa_density(v["h"])
        cl = (2 * v["m"] * G0 / (rho * v["V"] ** 2 * v["S"])).m_as("dimensionless")
        if not 0.15 < cl < 1.6:
            return False
    if "mf" in v and not _fuel_ok(SimpleNamespace(**v)):
        return False
    if shape.skill == "cantilever_tip_deflection":
        return (answer / v["L"]).m_as("dimensionless") < 0.05
    if shape.skill == "rod_elongation":
        return (v["F"] / (math.pi * v["d"] ** 2 / 4)).m_as("MPa") < 1200
    return True


# ---------------------------------------------------------------- wording

ASK = {
    "dynamic_pressure": ("What is the free-stream dynamic pressure?", "Find the dynamic pressure of the flow."),
    "drag_level_flight": ("What is the total drag in level flight?", "Find the drag force in steady level flight."),
    "lift_coefficient_cruise": ("What lift coefficient does it need in steady level flight?", "Find the lift coefficient in level flight."),
    "reynolds_number": ("What is the chord Reynolds number?", "Find the Reynolds number based on the wing chord."),
    "level_turn_radius": ("What is the radius of the turn?", "How large is the turn radius?"),
    "level_turn_rate": ("What is the rate of turn?", "How fast does the heading change?"),
    "rate_of_climb": ("Using the small-angle approximation, what is the rate of climb?",
                      "Assuming a shallow climb angle, find the steady rate of climb."),
    "glide_range": ("In still air, how far can it glide?", "What is the still-air glide distance?"),
    "breguet_jet_range": ("Using the Breguet range equation, what is the cruise range?", "Find the Breguet cruise range."),
    "breguet_prop_range": ("Using the Breguet range equation for propeller aircraft, what is the range?",
                           "Find the range from the propeller form of the Breguet equation."),
    "jet_endurance": ("Using the Breguet endurance equation, how long can it stay in the air?", "Find the Breguet endurance."),
    "rod_elongation": ("How much does the rod elongate?", "Find the elastic elongation of the rod."),
    "cantilever_tip_deflection": ("What is the tip deflection of the beam?", "Find the deflection at the free end."),
    "bolt_shear_stress": ("What is the average shear stress in each bolt?", "Find the average shear stress per bolt."),
}
NOUNS = {"m": "a mass of {m}", "S": "a wing area of {S}", "CLmax": "a maximum lift coefficient of {CLmax}",
         "c": "a wing chord of {c}", "LD": "a lift-to-drag ratio of {LD}"}
POLAR = ("Its drag polar is CD = CD0 + CL^2/(pi e AR) with CD0 = {CD0}, AR = {AR} and e = {e}.",
         "Its drag polar is parabolic: zero-lift drag coefficient {CD0}, aspect ratio {AR}, Oswald efficiency {e}.")


def _join(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def _aircraft_text(shape: Shape, names: set[str], rng: random.Random) -> list[str]:
    src = shape.sources()
    out: list[str] = []
    nouns = [NOUNS[n] for n in NOUNS if n in names]
    rng.shuffle(nouns)
    kind = "A propeller aircraft" if shape.skill == "breguet_prop_range" else rng.choice(("An aircraft", "An airplane"))
    if nouns:
        out.append(f"{kind} has {_join(nouns)}.")
        kind = "It"
    if "CD0" in names:
        polar = rng.choice(POLAR)
        out.append(polar if kind == "It" else polar.replace("Its", f"{kind}'s", 1))
        kind = "It"
    speed = {"mach_to_tas": "at Mach {M}", "stall_speed": "at {k} times its 1-g stall speed"}.get(src.get("V", ""))
    if speed is None and "V" in names:
        speed = rng.choice(("at a true airspeed of {V}", "at {V} (true airspeed)"))
    where = None
    if "h" in names:
        where = rng.choice(("at a geopotential altitude of {h} on an ISA day", "at {h} in the International Standard Atmosphere"))
    elif "rho" in names:
        where = "in air of density {rho}"
    flight = [x for x in (speed, where) if x]
    if flight:
        if len(flight) == 2 and rng.random() < 0.3:
            out.append(f"{flight[1][0].upper()}{flight[1][1:]}, {kind[0].lower() + kind[1:]} flies {flight[0]}.")
        else:
            out.append(f"{kind} flies {' '.join(flight)}.")
        kind = "It"
    if src.get("D") == "max_lift_to_drag" or (src.get("LD") and shape.skill != "glide_range"):
        out.append(rng.choice(("It flies at its maximum lift-to-drag ratio.", "The lift-to-drag ratio is the best one this polar allows.")))
    if "phi" in names:
        out.append(rng.choice(("It makes a coordinated level turn with a bank angle of {phi}.", "The pilot holds a steady level turn at {phi} of bank.")))
    if "T" in names:
        same = " The drag in the climb is taken equal to the drag in level flight at the same speed."
        out.append(rng.choice(("The engines deliver {T} of thrust.", "Available thrust is {T}.")) + same)
    if "height" in names:
        out.append(rng.choice(("All engines fail at a height of {height} above flat terrain and it glides at its best lift-to-drag ratio.",
                               "It starts a power-off glide at its maximum lift-to-drag ratio, {height} above the ground.")))
    if "eta" in names:
        out.append("The propeller efficiency is {eta} and the brake-specific fuel consumption is {bsfc}.")
    if "TSFC" in names:
        out.append("The thrust-specific fuel consumption is {TSFC}.")
    if "mf" in names:
        out.append(rng.choice(("It starts at a mass of {m0} and burns {mf} of fuel.", "The initial mass is {m0}, of which {mf} is fuel that will be burned.")))
    if shape.skill == "reynolds_number":
        out.append("Take the viscosity from Sutherland's law, mu = 1.458e-6 * T^1.5 / (T + 110.4) Pa·s with T in K.")
    return out


LOAD = {
    "rod_elongation": "The load is carried in pure tension by a solid round rod of diameter {d}, length {L} and Young's modulus {E}.",
    "cantilever_tip_deflection": "The load acts at the free end of a cantilever beam of length {L} with a solid rectangular section, {b} wide and {hb} deep in the load direction, and E = {E}.",
    "bolt_shear_stress": "The load is shared equally by {n} bolts of diameter {d} in single shear.",
}


def _text(shape: Shape, names: set[str], rng: random.Random) -> str:
    aircraft = _aircraft_text(shape, names, rng)
    if shape.skill in LOAD:
        aircraft.append(rng.choice((
            "A fairing on it has a drag area (drag coefficient times area) of {A}, so its air load is the dynamic pressure times this area.",
            "An air brake with a drag area CD*A of {A} is opened; its load is the free-stream dynamic pressure times CD*A.")))
        aircraft.append(LOAD[shape.skill])
    return " ".join([*aircraft, rng.choice(ASK[shape.skill])])


def _rocket(shape_id: str, draw: _Draw) -> tuple[Any, str]:
    """Values and text for a chain of burns. Returns (answer, question body)."""
    rng = draw.rng
    ve = lambda isp: isp * G0  # noqa: E731

    def remaining(m0: Any, dv: Any, isp: Any) -> Any:
        return m0 - _solve("propellant_for_delta_v", m0=m0, dv=dv, Isp=isp)

    if shape_id == "propellant_for_delta_v(dv=rocket_delta_v)":
        draw.leaf(ISP, "Isp1")
        draw.leaf(M0_ROCKET, "m1")
        draw.leaf(Param("mp", lambda c: 0.3 * c["m1"], lambda c: 0.85 * c["m1"], "kg", ("lb",), sig=3), "mp1")
        dv1 = _solve("rocket_delta_v", Isp=draw.values["Isp1"], m0=draw.values["m1"], mp=draw.values["mp1"])
        first = dv1.m_as("m/s")
        draw.leaf(Param("dv", first + 500, first + 5000, "m/s", ("km/s", "ft/s"), sig=3), "dv")
        draw.leaf(ISP, "Isp2")
        draw.leaf(Param("m2", 0.05 * draw.ctx["m1"], 0.1 * draw.ctx["m1"], "kg", ("lb",), sig=3), "m2")
        rest = draw.values["dv"] - dv1
        if not 200 < rest.m_as("m/s") < 2.3 * ve(draw.values["Isp2"]).m_as("m/s"):
            raise ValueError("second stage out of range")
        body = rng.choice((
            "A mission needs a total delta-v of {dv}. The first stage has a specific impulse of {Isp1}, starts at {m1} (everything included) and burns {mp1} of propellant. The second stage then delivers the rest of the delta-v; it starts at {m2} with a specific impulse of {Isp2}. Ignoring losses, how much propellant does the second stage burn?",
            "First stage: initial mass {m1}, propellant burned {mp1}, Isp {Isp1}. Second stage: initial mass {m2}, Isp {Isp2}. Together they must reach a delta-v of {dv}. Using the ideal rocket equation for both stages, find the propellant mass the second stage needs."))
        return _solve("propellant_for_delta_v", m0=draw.values["m2"], dv=rest, Isp=draw.values["Isp2"]), body

    draw.leaf(ISP)
    draw.leaf(M0_ROCKET)
    burns = shape_id.count("propellant_for_delta_v(") + shape_id.count("=propellant_for_delta_v)")
    last_is_dv = shape_id.startswith("rocket_delta_v")
    before = burns if last_is_dv else burns - 1
    mass = draw.values["m0"]
    for i in range(1, before + 1):
        draw.leaf(Param("dv", 200, 2500, "m/s", ("ft/s", "km/s"), sig=3), f"dv{i}")
        mass = remaining(mass, draw.values[f"dv{i}"], draw.values["Isp"])
    done = _join([f"{{dv{i}}}" for i in range(1, before + 1)])
    start = rng.choice(("A spacecraft with an initial mass of {m0} has an engine with a specific impulse of {Isp}.",
                        "An upper stage starts at {m0}; its engine has Isp = {Isp}."))
    earlier = (f"It first makes a burn of {done}." if before == 1 else f"It makes {'two' if before == 2 else 'three'} burns, of {done}, one after the other.")
    if last_is_dv:
        kg = mass.m_as("kg")
        draw.leaf(Param("mp", 0.1 * kg, 0.6 * kg, "kg", ("lb",), sig=3))
        body = f"{start} {earlier} Then it burns another {{mp}} of propellant. Using the ideal rocket equation, what delta-v does this last burn give?"
        return _solve("rocket_delta_v", Isp=draw.values["Isp"], m0=mass, mp=draw.values["mp"]), body
    draw.leaf(Param("dv", 200, 2500, "m/s", ("ft/s", "km/s"), sig=3), "dvlast")
    body = f"{start} {earlier} Then it makes a last burn of {{dvlast}}. Using the ideal rocket equation, how much propellant does this last burn use?"
    return _solve("propellant_for_delta_v", m0=mass, dv=draw.values["dvlast"], Isp=draw.values["Isp"]), body


# ---------------------------------------------------------------- shapes and items


@dataclass(frozen=True)
class Problem:
    """A shape with what the splits need to know about it."""

    id: str
    skill: str
    edges: tuple[str, ...]
    steps: int
    shape: Shape | None  # None for rocket chains

    @property
    def group(self) -> str:
        new = any(e in HELDOUT_EDGES or e not in TWO_SKILL_EDGES for e in self.edges)
        if self.steps == 2:
            return "pair_new" if new else "pair_trained"
        return "deep_new_edges" if new else "deep_trained_edges"


def _problems() -> tuple[dict[str, Problem], frozenset[str]]:
    # drag, load and similar inputs always come from another skill here; a shape where they do not is a single skill
    must_derive = {"D", "F"}
    out = {}
    for sid, s in all_shapes().items():
        if must_derive & s.leaves():
            continue
        out[sid] = Problem(sid, s.skill, tuple(sorted(set(s.edges))), _unique_steps(s), s)
    for sid, edges in ROCKET_SHAPES.items():
        out[sid] = Problem(sid, sid.split("(")[0], tuple(sorted(set(edges))), 1 + len(edges), None)
    pairs = frozenset(p.edges[0] for p in out.values() if p.steps == 2)
    return out, pairs


PROBLEMS, TWO_SKILL_EDGES = _problems()
SPLITS: dict[str, tuple[str, ...]] = {
    "test_comp_deep": ("deep_trained_edges", "deep_new_edges"),
    "test_comp_new": ("pair_new",),
    "val_comp": ("pair_trained",),
    "train_comp": ("pair_trained",),
}


def instantiate(p: Problem, rng: random.Random, mixed: bool, max_attempts: int = 3000) -> dict[str, Any]:
    t = TRAIN_TEMPLATES[p.skill]
    for _ in range(max_attempts):
        draw = _Draw(rng, mixed)
        try:
            if p.shape is None:
                answer, body = _rocket(p.id, draw)
            else:
                answer = _evaluate(p.shape, draw)
                if not _plausible(p.shape, draw.values, answer):
                    continue
                body = _text(p.shape, set(draw.given), rng)
            unit = t.answer_units[0]
            if mixed and len(t.answer_units) > 1 and rng.random() < draw.alt_prob:
                unit = rng.choice(t.answer_units[1:])
            value = answer.to(unit).magnitude
        except (ValueError, ZeroDivisionError, OverflowError):
            continue
        if not math.isfinite(value) or value <= 0:
            continue
        converted = draw.converted or unit != t.answer_units[0]
        body = body.format(**{k: g["text"] for k, g in draw.given.items()})
        return {
            "template": p.id,
            "family": t.family,
            "difficulty": p.steps,
            "unit_mode": "mixed" if converted else "canonical",
            "question": f"{body} {t.answer_instruction(unit)}",
            "given": draw.given,
            "answer": {"value": value, "unit": unit, "unit_display": display_unit(unit),
                       "text": render_quantity(fmt_sig(value, 4), unit), "rtol": RTOL},
            "edges": list(p.edges),
            "tags": [p.group],
        }
    raise SamplingError(f"{p.id}: no valid sample after {max_attempts} attempts")


def generate_split(split: str, n: int, seed: int, seen: set[str], mixed_prob: float = 0.5) -> list[dict[str, Any]]:
    """Round-robin over the shapes of the split, like `generate.generate_split`."""
    ids = sorted(i for i, p in PROBLEMS.items() if p.group in SPLITS[split])
    items: list[dict[str, Any]] = []
    counter = 0
    while len(items) < n:
        pid = ids[counter % len(ids)]
        rng = random.Random(_seed(seed, split, pid, counter))
        counter += 1
        item = instantiate(PROBLEMS[pid], rng, mixed=rng.random() < mixed_prob)
        h = _qhash(item["question"])
        if h in seen:
            continue
        seen.add(h)
        items.append({"id": f"{split}-{len(items):06d}", "split": split, **item})
    if split == "train_comp":
        random.Random(_seed(seed, "shuffle")).shuffle(items)
    return items


def build(out: Path, seed: int, sizes: dict[str, int]) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    manifest: dict[str, Any] = {"generator_version": __version__, "seed": seed, "heldout_edges": sorted(HELDOUT_EDGES),
                                "trained_edges": sorted(TWO_SKILL_EDGES - HELDOUT_EDGES), "splits": {}}
    for split in SPLITS:  # test sets first, so they do not depend on the size of the training split
        items = generate_split(split, sizes[split], seed, seen)
        path = out / f"{split}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        manifest["splits"][split] = {
            "file": path.name, "n": len(items), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "per_template": dict(sorted(Counter(i["template"] for i in items).items())),
            "per_group": dict(Counter(i["tags"][0] for i in items)),
        }
        print(f"{split:15s} {len(items):6d} items -> {path}", file=sys.stderr)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/v1"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train", type=int, default=10_000)
    ap.add_argument("--val", type=int, default=400)
    ap.add_argument("--test", type=int, default=1_000)
    ap.add_argument("--preview", type=int, default=0, metavar="N", help="print N samples per shape and exit")
    args = ap.parse_args(argv)
    if args.preview:
        for pid, p in PROBLEMS.items():
            print(f"=== {pid}  [{p.steps} skills, {p.group}]")
            for k in range(args.preview):
                rng = random.Random(_seed(args.seed, "preview", pid, k))
                item = instantiate(p, rng, mixed=rng.random() < 0.5)
                print(f"  Q: {item['question']}\n  A: {item['answer']['text']}")
        return
    build(args.out, args.seed, {"train_comp": args.train, "val_comp": args.val,
                                "test_comp_new": args.test, "test_comp_deep": args.test})


if __name__ == "__main__":
    main()
