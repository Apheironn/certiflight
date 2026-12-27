"""Test set that asks the 25 trained calculations in other forms.

    python -m certiflight.forms --out data/v3 --exclude data/v0 data/v1

Every problem is drawn once and written in four forms, so the forms differ in nothing but the question:

  direct    a phrasing of the training generator (the control)
  reworded  same values, same unknown, words that the generator never uses
  extra     the direct question with one sentence of irrelevant values in front
  inverse   the usual result is given and one of the usual inputs is asked for

The inverse reference comes from the unchanged forward formula of the template, solved numerically for the values as
displayed. This file is a test: nothing in it may be used for training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .generate import _qhash, _seed
from .templates import TRAIN_TEMPLATES, Template, instantiate
from .units import Q_, display_unit, fmt_sig, render_quantity

FORMS = ("direct", "reworded", "extra", "inverse")
INVERSE_RTOL = 0.02  # wider than for the direct question: solving backwards can amplify rounded constants
SUTHERLAND = "mu = 1.458e-6 * T^1.5 / (T + 110.4) Pa·s with T in K"


@dataclass(frozen=True)
class Form:
    reworded: tuple[str, str]  # a description in everyday words, a list of symbols
    unknown: str  # parameter of the template that the inverse question asks for
    unknown_name: str
    inverse: tuple[str, str]  # {y} is the result of the direct question
    keep: Callable[[dict[str, float]], bool] | None = None  # on the inputs in canonical units


SPEC: dict[str, Form] = {
    "isa_density": Form(
        ("A weather balloon rising through the standard atmosphere has reached {h}. How dense is the surrounding air?",
         "Determine rho of the ISA model atmosphere for H = {h}."),
        "h", "geopotential altitude",
        ("At what geopotential altitude in the International Standard Atmosphere is the air density {y}?",
         "The air around an aircraft has a density of {y}. Assuming ISA conditions, at what geopotential altitude is it flying?"),
        lambda c: c["h"] > 1500,
    ),
    "isa_pressure": Form(
        ("How high is the air pressure outside an airplane at {h}, if the atmosphere follows the ISA model?",
         "Determine the ambient pressure p of the ISA model atmosphere for H = {h}."),
        "h", "geopotential altitude",
        ("At what geopotential altitude in the International Standard Atmosphere is the static pressure {y}?",
         "A probe in the standard atmosphere measures a static pressure of {y}. At what geopotential altitude is it?"),
        lambda c: c["h"] > 1500,
    ),
    "speed_of_sound": Form(
        ("There is a loud bang at {h} in the standard atmosphere. How fast does the sound travel through the air there?",
         "Determine the sonic velocity a of the ISA model atmosphere for H = {h}."),
        "h", "geopotential altitude",
        ("Below 11 km in the International Standard Atmosphere, at what geopotential altitude is the speed of sound {y}?",
         "An aircraft in the ISA troposphere measures a local speed of sound of {y}. What is its geopotential altitude?"),
        lambda c: 2500 < c["h"] < 10_500,
    ),
    "mach_to_tas": Form(
        ("The Machmeter of a business jet reads {M}. The jet is at {h} and the atmosphere is standard. How fast does it move relative to the air?",
         "Determine V for flight at M = {M} and H = {h}, ISA."),
        "M", "Mach number",
        ("An aircraft has a true airspeed of {y} at a geopotential altitude of {h} on an ISA day. What is its Mach number?",
         "On a standard (ISA) day, what Mach number corresponds to a true airspeed of {y} at {h}?"),
    ),
    "dynamic_pressure": Form(
        ("A wind tunnel runs at {V} with air of density {rho}. By how much does the total pressure exceed the static pressure, if the flow is treated as incompressible?",
         "Determine the kinetic pressure q of an air stream with rho = {rho} and V = {V}."),
        "V", "true airspeed",
        ("The dynamic pressure on an aircraft is {y} in air of density {rho}. What is its true airspeed?",
         "At what speed does air of density {rho} have a dynamic pressure of {y}?"),
    ),
    "lift_coefficient_cruise": Form(
        ("A {m} airplane with {S} of wing neither climbs nor accelerates. It is at {h} in the standard atmosphere and moves at {V} relative to the air. What value of CL is its wing working at?",
         "Steady level flight, ISA, H = {h}, V = {V} (true), m = {m}, S = {S}. Determine CL."),
        "V", "true airspeed",
        ("An aircraft with a mass of {m} and a wing area of {S} is to fly level at a lift coefficient of {y} at a geopotential altitude of {h} (ISA). What true airspeed does it need?",
         "At what true airspeed does an airplane of mass {m} with a wing area of {S} fly steadily and level with CL = {y} at {h} on an ISA day?"),
    ),
    "stall_speed": Form(
        ("How slowly can a {m} airplane fly straight and level at {h} in the standard atmosphere before the flow over its wing separates? The wing has an area of {S} and reaches a lift coefficient of at most {CLmax}. State the speed relative to the air.",
         "ISA, H = {h}, m = {m}, S = {S}, CL,max = {CLmax}. Determine the minimum true airspeed for steady level flight."),
        "CLmax", "maximum lift coefficient",
        ("An aircraft with a mass of {m} and a wing area of {S} stalls in level flight at a true airspeed of {y} at a geopotential altitude of {h} (ISA). What is its maximum lift coefficient?",
         "What CL,max does an airplane of mass {m} with {S} of wing area need for a 1-g stall speed of {y} (TAS) at {h} on an ISA day?"),
    ),
    "drag_level_flight": Form(
        ("How hard must the engines of a {m} airplane push to hold a constant {V} at constant height? The air has a density of {rho}. The wing has an area of {S} and an aspect ratio of {AR}. The drag polar is parabolic, with a zero-lift coefficient of {CD0} and an Oswald factor of {e}.",
         "Steady level flight, parabolic polar: m = {m}, S = {S}, V = {V}, rho = {rho}, AR = {AR}, e = {e}, CD0 = {CD0}. Determine D."),
        "CD0", "zero-lift drag coefficient",
        ("An aircraft of mass {m} with wing area {S}, aspect ratio {AR} and Oswald efficiency factor {e} flies level at {V} in air of density {rho}. Its total drag is {y}. Using the parabolic drag polar CD = CD0 + CL^2/(pi e AR), what is its zero-lift drag coefficient?",
         "A {m} airplane in steady level flight at a true airspeed of {V} needs {y} of thrust where the air density is {rho}. Wing area is {S}, AR = {AR}, e = {e}. Assuming a parabolic drag polar, find CD0."),
    ),
    "max_lift_to_drag": Form(
        ("How many metres forward can an airplane glide in still air for each metre it sinks, at best? Its wing has an aspect ratio of {AR} and an Oswald factor of {e}. The drag polar is parabolic and starts at {CD0} for zero lift.",
         "Parabolic polar, CD0 = {CD0}, e = {e}, AR = {AR}. Determine the best glide ratio."),
        "CD0", "zero-lift drag coefficient",
        ("An aircraft with a parabolic drag polar, aspect ratio {AR} and Oswald efficiency {e} has a maximum lift-to-drag ratio of {y}. What is its zero-lift drag coefficient?",
         "Given (L/D)max = {y}, AR = {AR} and e = {e}, find CD0, assuming CD = CD0 + CL^2/(pi e AR)."),
    ),
    "reynolds_number": Form(
        ("A wing section measures {c} from nose to tail and moves at {V} through the standard atmosphere at {h}. How large is the ratio of inertial to viscous forces, based on this length? The viscosity is " + SUTHERLAND + ".",
         "ISA, H = {h}, V = {V}, c = {c}, " + SUTHERLAND + ". Determine Re."),
        "V", "true airspeed",
        ("A wing with a mean aerodynamic chord of {c} flies at a geopotential altitude of {h} (ISA) with a chord Reynolds number of {y}. Using Sutherland's law " + SUTHERLAND + ", what is its true airspeed?",
         "At what true airspeed does a wing with a chord of {c} reach a Reynolds number of {y} at {h} on an ISA day? Take the viscosity from " + SUTHERLAND + "."),
    ),
    "breguet_jet_range": Form(
        ("A jet has a mass of {m0} at the top of climb and uses {mf} of fuel until the top of descent. In between it holds {V} true airspeed and a lift-to-drag ratio of {LD}. Its engines consume {c} per unit of thrust. What distance lies between the two points in still air?",
         "Jet, constant V and L/D: V = {V}, L/D = {LD}, TSFC = {c}, initial mass {m0}, fuel used {mf}. Determine the distance flown."),
        "mf", "fuel mass",
        ("A jet transport cruises at a constant true airspeed of {V} with a lift-to-drag ratio of {LD} and a thrust-specific fuel consumption of {c}. Cruise starts at a mass of {m0} and covers a range of {y}. Using the Breguet range equation, how much fuel is burned?",
         "How much fuel does a jet need for a cruise range of {y} if it starts at {m0}, holds L/D = {LD} and {V} TAS, and its TSFC is {c}? Use the Breguet range equation."),
    ),
    "breguet_prop_range": Form(
        ("How far does a propeller airplane get on {mf} of fuel in still air? It has a mass of {m0} when it starts the cruise and keeps a lift-to-drag ratio of {LD}. Its engine consumes {bsfc}, and the propeller turns a fraction {eta} of the shaft power into thrust power.",
         "Propeller aircraft, constant L/D: eta = {eta}, BSFC = {bsfc}, L/D = {LD}, initial mass {m0}, fuel used {mf}. Determine the distance flown."),
        "LD", "lift-to-drag ratio",
        ("A propeller aircraft has a propulsive efficiency of {eta} and a brake-specific fuel consumption of {bsfc}. It begins cruise at {m0}, burns {mf} of fuel and covers a range of {y}. Using the Breguet range equation for propeller aircraft, what is its lift-to-drag ratio?",
         "What L/D does a turboprop need for a range of {y} with {mf} of cruise fuel? BSFC = {bsfc}, propeller efficiency {eta}, initial cruise mass {m0}. Use the propeller form of the Breguet equation."),
    ),
    "jet_endurance": Form(
        ("A jet waits for permission to land. It has a mass of {m0} at the start of the wait and can spare {mf} of fuel. It keeps a lift-to-drag ratio of {LD}, and its engines consume {c} per unit of thrust. After what time is the spare fuel gone, if the wait is treated as level flight?",
         "Jet, constant L/D = {LD}, TSFC = {c}, initial mass {m0}, fuel used {mf}. Determine the flight time."),
        "mf", "fuel mass",
        ("A jet aircraft must loiter for {y} at a lift-to-drag ratio of {LD}. TSFC is {c} and the loiter starts at a mass of {m0}. How much fuel does it burn?",
         "How much fuel does a jet need for a Breguet endurance of {y} with L/D = {LD}, TSFC = {c} and an initial mass of {m0}?"),
    ),
    "level_turn_radius": Form(
        ("An airplane circles at constant height with its wings tilted {phi} from the horizontal and without slipping. It moves at {V} relative to the air. How far is its path from the centre of the circle?",
         "Coordinated level turn, V = {V}, phi = {phi}. Determine R."),
        "phi", "bank angle",
        ("An aircraft performs a coordinated level turn with a radius of {y} at a true airspeed of {V}. What is its bank angle?",
         "What bank angle is needed for a steady, level, coordinated turn of radius {y} at {V} TAS?"),
    ),
    "level_turn_rate": Form(
        ("An airplane circles at constant height with its wings tilted {phi} from the horizontal and without slipping. It moves at {V} relative to the air. What is the angular velocity of its flight path?",
         "Coordinated level turn, V = {V}, phi = {phi}. Determine omega."),
        "V", "true airspeed",
        ("An aircraft performs a coordinated level turn with a bank angle of {phi} and a turn rate of {y}. What is its true airspeed?",
         "At what true airspeed does a steady, level, coordinated turn with {phi} of bank have a turn rate of {y}?"),
    ),
    "rate_of_climb": Form(
        ("How quickly does a {m} airplane gain height at a steady {V}, if its engines push with {T} and the air resists with {D}? The flight path is only slightly inclined.",
         "Steady shallow climb: m = {m}, V = {V} (true), T = {T}, D = {D}. Determine the vertical speed."),
        "T", "thrust",
        ("An aircraft of mass {m} climbs steadily at a rate of climb of {y} at a true airspeed of {V}. The drag is {D}. Using the small-angle approximation, how much thrust do its engines deliver?",
         "What thrust does a {m} airplane need for a steady rate of climb of {y} at {V} TAS with a drag of {D}? Assume a shallow climb angle."),
    ),
    "glide_range": Form(
        ("The engine of an airplane stops {h} above a flat plain. For every metre it sinks, the airplane moves {LD} metres forward. There is no wind. How far away is the most distant field it can reach?",
         "Power-off flight in still air, L/D = {LD}, height above ground {h}. Determine the horizontal distance covered until touchdown."),
        "LD", "lift-to-drag ratio",
        ("A glider starts from {h} above flat ground and covers {y} in still air until it lands. What is its lift-to-drag ratio?",
         "What L/D does an aircraft without engine power need to glide {y} in still air from a height of {h}?"),
    ),
    "rod_elongation": Form(
        ("By how much does a solid round tie bar stretch when it is pulled with {F}? Without load it is {L} long and {d} thick. Its elastic modulus is {E}.",
         "Solid round bar in tension, linear elastic: F = {F}, L = {L}, d = {d}, E = {E}. Determine delta L."),
        "d", "diameter",
        ("A solid circular rod of length {L} carries an axial tensile load of {F} and elongates by {y}. Its Young's modulus is {E}. Assuming linear elastic behaviour, what is its diameter?",
         "What diameter must a solid round bar of length {L} and E = {E} have to elongate by {y} under an axial force of {F}?"),
    ),
    "cantilever_tip_deflection": Form(
        ("A solid rectangular bar sticks out {L} from a wall. It is {b} wide and {h} high, with an elastic modulus of {E}. How far does its free end move down when it is loaded there with {P}? Ignore the weight of the bar.",
         "Beam clamped at one end, force P = {P} at the other end, L = {L}, E = {E}, solid rectangle b = {b}, h = {h} (h in the load direction). Determine the displacement of the loaded end."),
        "h", "section depth",
        ("A cantilever beam of length {L} has a solid rectangular cross-section {b} wide. It is made of a material with E = {E} and carries a point load of {P} at its free end, which deflects by {y}. How deep is the section in the load direction?",
         "What depth must a cantilever (length {L}, rectangular section width {b}, Young's modulus {E}) have to deflect by {y} at the tip under a tip load of {P}? Use Euler-Bernoulli beam theory."),
    ),
    "simply_supported_bending_stress": Form(
        ("A solid rectangular plank, {b} wide and {h} high, rests on two supports {L} apart. It is loaded evenly along its whole length with {w}. How large is the tensile stress at the bottom in the middle of the span?",
         "Beam on two supports, span L = {L}, uniform load q = {w}, solid rectangle b = {b}, h = {h}. Determine sigma_max."),
        "w", "uniformly distributed load",
        ("A simply supported beam with a span of {L} has a solid rectangular section {b} wide and {h} deep. Under a uniformly distributed load its maximum bending stress is {y}. How large is the load per unit length?",
         "What uniform load per unit length produces a peak bending stress of {y} in a simply supported rectangular beam (width {b}, depth {h}, span {L})?"),
    ),
    "thermal_stress": Form(
        ("A rail is clamped so that its length cannot change. The sun warms it evenly by {dT}. Its elastic modulus is {E} and its coefficient of linear expansion is {alpha}. How large is the compressive stress that builds up?",
         "Bar between rigid walls, E = {E}, alpha = {alpha}, delta T = {dT}. Determine the magnitude of sigma."),
        "dT", "temperature rise",
        ("A bar fixed rigidly at both ends has a Young's modulus of {E} and a coefficient of thermal expansion of {alpha}. After uniform heating the magnitude of its thermal stress is {y}. By how much was it heated?",
         "What uniform temperature rise produces a thermal stress of magnitude {y} in a fully constrained member with E = {E} and alpha = {alpha}?"),
    ),
    "bolt_shear_stress": Form(
        ("Two overlapping plates are pulled apart with {F}. The number of identical bolts holding them together is {n}, each {d} thick. Every bolt is loaded in one cross-section and takes the same share. What is the average tangential stress in that cross-section?",
         "Bolted joint, single shear, equal load sharing: number of bolts {n}, d = {d}, total load F = {F}. Determine tau."),
        "d", "bolt diameter",
        ("A lap joint transfers a load of {F} through {n} identical bolts in single shear. The load is shared equally and the average shear stress in each bolt is {y}. What is the shank diameter of the bolts?",
         "What diameter do {n} fasteners in single shear need to carry a total shear force of {F} at an average shear stress of {y} per fastener?"),
    ),
    "thin_wall_hoop_stress": Form(
        ("A long pipe with a thin wall is inflated until the pressure inside is {p} higher than outside. From its axis to the wall it measures {r}, and the wall is {t} thick. What stress acts in the wall in the direction of the circumference?",
         "Thin-walled cylinder, r = {r}, t = {t}, gauge pressure {p}. Determine sigma_theta."),
        "t", "wall thickness",
        ("A thin-walled cylindrical pressure vessel with a radius of {r} holds an internal gauge pressure of {p}. Its hoop stress is {y}. What is the wall thickness?",
         "What wall thickness gives a cylindrical tank of radius {r} a hoop stress of {y} at a gauge pressure of {p}? Use thin-wall theory."),
    ),
    "rocket_delta_v": Form(
        ("A rocket has a mass of {m0} at ignition, and {mp} of this is propellant, all of which is used. The specific impulse of its engine is {Isp}. By how much does its speed increase, far from any planet?",
         "Ideal rocket, Isp = {Isp}, initial mass {m0}, propellant used {mp}. Determine the change in speed."),
        "Isp", "specific impulse",
        ("A rocket stage with an initial mass of {m0} burns {mp} of propellant and delivers a delta-v of {y}. Ignoring gravity and drag losses, what is the specific impulse of its engine?",
         "What Isp does a stage with a liftoff mass of {m0} and a propellant mass of {mp} need for an ideal delta-v of {y}? Use the Tsiolkovsky rocket equation."),
    ),
    "propellant_for_delta_v": Form(
        ("A satellite has a mass of {m0} before it fires its engine. The burn changes its speed by {dv}, and the specific impulse is {Isp}. How much lighter is the satellite afterwards, if the rocket equation holds exactly?",
         "Ideal rocket, Isp = {Isp}, initial mass {m0}, change in speed {dv}. Determine the propellant used."),
        "m0", "initial mass",
        ("A spacecraft burns {y} of propellant in a {dv} manoeuvre. Its engine has a specific impulse of {Isp}. What was the mass of the spacecraft before the burn (ideal rocket equation)?",
         "Using the Tsiolkovsky rocket equation, find the initial mass of a vehicle that needs {y} of propellant for a delta-v of {dv} with an engine Isp of {Isp}."),
    ),
}  # fmt: skip


def _extra(family: str, rng: random.Random) -> str:
    """One sentence of true but irrelevant values."""
    if family == "structures":
        return (f"The material has a Poisson's ratio of {rng.uniform(0.27, 0.35):.2f} and a thermal conductivity of "
                f"{rng.randrange(15, 200)} W/(m·K).")  # fmt: skip
    if family == "propulsion":
        return f"The vehicle is {rng.uniform(4, 40):.1f} m long and its electrical system needs {rng.randrange(200, 3000, 10)} W."
    if family == "atmosphere":
        return (f"The nearest runway is {rng.randrange(1200, 3900, 50)} m long and the control tower is "
                f"{rng.randrange(18, 90)} m high.")  # fmt: skip
    return (f"The airframe has logged {rng.randrange(900, 42_000, 100)} flight hours and its tyres are inflated to "
            f"{rng.randrange(250, 1400, 10)} kPa.")  # fmt: skip


def solve_inverse(
    t: Template, given: dict[str, dict[str, Any]], unknown: str, start: float, unit: str, target: Any
) -> float:
    """Value of `unknown` (in `unit`) for which the forward formula gives `target`; secant steps from a nearby value."""
    base = {k: Q_(g["value"], g["unit"]) for k, g in given.items() if k != unknown}
    goal = target.magnitude

    def gap(x: float) -> float:
        return t.solve(SimpleNamespace(**base, **{unknown: Q_(x, unit)})).to(target.units).magnitude / goal - 1

    x0, x1 = start, start * 1.001
    f0, f1 = gap(x0), gap(x1)
    for _ in range(30):
        if abs(f1) < 1e-12 or f1 == f0:
            break
        x0, f0, x1 = x1, f1, x1 - f1 * (x1 - x0) / (f1 - f0)
        f1 = gap(x1)
    if abs(f1) > 1e-9 or not 0.8 < x1 / start < 1.25:
        raise ValueError(f"{t.id}: no inverse near {start} {unit}")
    return x1


def _instruction(name: str, unit: str) -> str:
    return (
        f"Give the {name} as a dimensionless number."
        if unit == "dimensionless"
        else f"Give the {name} in {display_unit(unit)}."
    )


def write_forms(t: Template, item: dict[str, Any], rng: random.Random) -> dict[str, dict[str, Any]]:
    """The four forms of one problem drawn by `templates.instantiate`."""
    spec, given = SPEC[t.id], item["given"]
    texts = {k: g["text"] for k, g in given.items()}
    wording = rng.randrange(2)
    unit = item["answer"]["unit"]
    end = (
        "Give the answer as a dimensionless number."
        if unit == "dimensionless"
        else f"Give the answer in {display_unit(unit)}."
    )
    out = {
        "direct": dict(item),
        "reworded": {**item, "phrasing": wording, "question": f"{spec.reworded[wording].format(**texts)} {end}"},
        "extra": {**item, "question": f"{_extra(t.family, rng)} {item['question']}"},
    }
    asked = given[spec.unknown]
    shown = fmt_sig(item["answer"]["value"], 4)
    value = solve_inverse(t, given, spec.unknown, asked["value"], asked["unit"], Q_(float(shown), unit))
    y = {"value": float(shown), "unit": unit, "text": render_quantity(shown, unit)}
    rest = {k: g for k, g in given.items() if k != spec.unknown}
    body = spec.inverse[wording].format(**{k: g["text"] for k, g in rest.items()}, y=y["text"])
    out["inverse"] = {
        **item,
        "phrasing": wording,
        "question": f"{body} {_instruction(spec.unknown_name, asked['unit'])}",
        "given": {**rest, "y": y},
        "answer": {
            "value": value,
            "unit": asked["unit"],
            "unit_display": display_unit(asked["unit"]),
            "text": render_quantity(fmt_sig(value, 4), asked["unit"]),
            "rtol": max(INVERSE_RTOL, t.rtol),
        },
    }
    return out


def generate(per_template: int, seed: int, seen: set[str], mixed_prob: float = 0.5) -> list[dict[str, Any]]:
    items = []
    for tid in sorted(SPEC):
        t, spec, k, counter = TRAIN_TEMPLATES[tid], SPEC[tid], 0, 0
        while k < per_template:
            rng = random.Random(_seed(seed, "test_forms", tid, counter))
            counter += 1
            item = instantiate(t, rng, mixed_units=rng.random() < mixed_prob)
            canonical = {
                p.name: Q_(item["given"][p.name]["value"], item["given"][p.name]["unit"]).to(p.unit).magnitude
                for p in t.params
            }
            if spec.keep is not None and not spec.keep(canonical):
                continue
            forms = write_forms(t, item, rng)
            if forms["inverse"]["answer"]["text"].split()[0] in forms["inverse"]["question"].split():
                continue  # the answer stands in the question by chance
            hashes = {_qhash(f["question"]) for f in forms.values()}
            if hashes & seen:
                continue
            seen |= hashes
            for form in FORMS:
                items.append(
                    {
                        "id": f"forms-{tid}-{k:02d}-{form}",
                        "split": "test_forms",
                        **forms[form],
                        "tags": [f"form:{form}"],
                    }
                )
            k += 1
    return items


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/v3"))
    ap.add_argument("--per-template", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude", type=Path, nargs="*", default=[], help="folders whose questions must not appear again")
    args = ap.parse_args(argv)
    seen = {
        _qhash(json.loads(line)["question"])
        for d in args.exclude
        for f in sorted(d.glob("*.jsonl"))
        for line in f.open(encoding="utf-8")
    }
    print(f"{len(seen)} questions excluded")
    items = generate(args.per_template, args.seed, seen)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "test_forms.jsonl"
    path.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8", newline="\n")
    manifest = {"seed": args.seed, "n": len(items), "per_form": dict(Counter(i["tags"][0] for i in items)),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}  # fmt: skip
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
