import math
import random

import pytest

from certiflight.compose import (
    HELDOUT_EDGES,
    PROBLEMS,
    SPLITS,
    TWO_SKILL_EDGES,
    generate_split,
    instantiate,
)
from certiflight.templates import TRAIN_TEMPLATES
from certiflight.units import Q_

SI = {"m": "kg", "S": "m**2", "h": "m", "rho": "kg/m**3", "V": "m/s", "T": "N", "phi": "rad", "c": "m", "height": "m",
      "TSFC": "kg/(N*s)", "m0": "kg", "mf": "kg", "mp": "kg", "bsfc": "kg/(W*s)", "A": "m**2", "d": "m", "L": "m",
      "E": "Pa", "b": "m", "hb": "m", "Isp": "s", "Isp1": "s", "Isp2": "s", "m1": "kg", "m2": "kg", "mp1": "kg"}
OUT = {"dynamic_pressure": "Pa", "drag_level_flight": "N", "lift_coefficient_cruise": "", "reynolds_number": "",
       "level_turn_radius": "m", "level_turn_rate": "rad/s", "rate_of_climb": "m/s", "glide_range": "m",
       "breguet_jet_range": "m", "breguet_prop_range": "m", "jet_endurance": "s", "rod_elongation": "m",
       "cantilever_tip_deflection": "m", "bolt_shear_stress": "Pa", "propellant_for_delta_v": "kg", "rocket_delta_v": "m/s"}
G = 9.80665


def isa(h):
    if h <= 11000:
        t = 288.15 - 0.0065 * h
        p = 101325 * (t / 288.15) ** (G / (0.0065 * 287.05287))
    else:
        t = 216.65
        p = 22632.06 * math.exp(-G * (h - 11000) / (287.05287 * t))
    return t, p / (287.05287 * t)


def reference(item):
    """The answer in SI, from the given values only, with plain floats and without the template formulas."""
    sid = item["template"]
    v = {}
    for k, g in item["given"].items():
        unit = "m/s" if k.startswith("dv") else SI.get(k, "dimensionless")
        v[k] = Q_(g["value"], g["unit"]).to(unit).magnitude
    skill = sid.split("(")[0]
    if skill in ("propellant_for_delta_v", "rocket_delta_v"):
        if "Isp1" in v:
            dv1 = v["Isp1"] * G * math.log(v["m1"] / (v["m1"] - v["mp1"]))
            return v["m2"] * (1 - math.exp((dv1 - v["dv"]) / (v["Isp2"] * G)))
        ve = v["Isp"] * G
        mass = v["m0"] * math.exp(-sum(x for k, x in v.items() if k.startswith("dv") and k != "dvlast") / ve)
        if skill == "rocket_delta_v":
            return -ve * math.log(1 - v["mp"] / mass)
        return mass * (1 - math.exp(-v["dvlast"] / ve))
    temp, rho = isa(v["h"]) if "h" in v else (None, v.get("rho"))
    speed = v.get("V")
    if "M" in v:
        speed = v["M"] * math.sqrt(1.4 * 287.05287 * temp)
    if "CLmax" in v:
        speed = v["k"] * math.sqrt(2 * v["m"] * G / (rho * v["S"] * v["CLmax"]))
    q = 0.5 * rho * speed**2 if rho and speed else None
    best = math.sqrt(math.pi * v["AR"] * v["e"] / (4 * v["CD0"])) if "CD0" in v else None
    if skill in ("drag_level_flight", "rate_of_climb"):
        if "S" in v:
            cl = v["m"] * G / (q * v["S"])
            drag = q * v["S"] * (v["CD0"] + cl**2 / (math.pi * v["e"] * v["AR"]))
        else:
            drag = v["m"] * G / best
        return drag if skill == "drag_level_flight" else speed * (v["T"] - drag) / (v["m"] * G)
    fuel = -math.log(1 - v["mf"] / v["m0"]) if "mf" in v else None
    force = q * v["A"] if "A" in v else None
    return {
        "dynamic_pressure": lambda: q,
        "lift_coefficient_cruise": lambda: v["m"] * G / (q * v["S"]),
        "reynolds_number": lambda: rho * speed * v["c"] / (1.458e-6 * temp**1.5 / (temp + 110.4)),
        "level_turn_radius": lambda: speed**2 / (G * math.tan(v["phi"])),
        "level_turn_rate": lambda: G * math.tan(v["phi"]) / speed,
        "glide_range": lambda: best * v["height"],
        "breguet_jet_range": lambda: speed * best * fuel / (v["TSFC"] * G),
        "jet_endurance": lambda: best * fuel / (v["TSFC"] * G),
        "breguet_prop_range": lambda: v["eta"] * best * fuel / (v["bsfc"] * G),
        "rod_elongation": lambda: 4 * force * v["L"] / (math.pi * v["d"] ** 2 * v["E"]),
        "cantilever_tip_deflection": lambda: 4 * force * v["L"] ** 3 / (v["E"] * v["b"] * v["hb"] ** 3),
        "bolt_shear_stress": lambda: 4 * force / (v["n"] * math.pi * v["d"] ** 2),
    }[skill]()


@pytest.mark.parametrize("pid", PROBLEMS)
def test_answers_match_an_independent_calculation(pid):
    p = PROBLEMS[pid]
    for k in range(12):
        item = instantiate(p, random.Random(f"{pid}-{k}"), mixed=bool(k % 2))
        got = Q_(item["answer"]["value"], item["answer"]["unit"]).to(OUT[p.skill] or "dimensionless").magnitude
        assert got == pytest.approx(reference(item), rel=1e-5), item["question"]
        assert "{" not in item["question"]
        for name, g in item["given"].items():  # everything needed is stated
            assert g["text"] in item["question"], (name, item["question"])


def test_groups_and_edges():
    assert HELDOUT_EDGES < TWO_SKILL_EDGES
    assert len(TWO_SKILL_EDGES) == 21 and len(HELDOUT_EDGES) == 7
    trained = {e for p in PROBLEMS.values() if p.group == "pair_trained" for e in p.edges}
    assert not trained & HELDOUT_EDGES
    assert {p.steps for p in PROBLEMS.values() if p.group.startswith("deep")} == {3, 4}
    assert all(set(p.edges) <= trained for p in PROBLEMS.values() if p.group == "deep_trained_edges")
    assert all(e.split(">")[i] in TRAIN_TEMPLATES for e in TWO_SKILL_EDGES for i in (0, 1))


def test_old_composition_test_is_unreachable():
    for pid, p in PROBLEMS.items():
        assert "thin_wall_hoop_stress" not in pid and "isa_pressure" not in pid  # cabin pressure > hoop stress
        assert "mach_to_tas>breguet_jet_range" not in p.edges
        if "stall_speed" in pid:  # the stall speed is always the 1-g one
            item = instantiate(p, random.Random(1), mixed=False)
            assert "1-g stall speed" in item["question"]


def test_splits_are_disjoint_and_reproducible():
    seen: set[str] = set()
    splits = {s: generate_split(s, 60, 0, seen) for s in SPLITS}
    questions = [i["question"] for items in splits.values() for i in items]
    assert len(set(questions)) == len(questions)
    assert splits["test_comp_deep"] == generate_split("test_comp_deep", 60, 0, set())
    assert {i["tags"][0] for i in splits["train_comp"]} == {"pair_trained"}
    assert {i["tags"][0] for i in splits["test_comp_new"]} == {"pair_new"}
