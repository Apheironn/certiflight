"""The inverse questions are checked against formulas written out by hand, independent of the templates."""

import math
import random

import pytest

from certiflight.forms import FORMS, SPEC, generate
from certiflight.templates import TRAIN_TEMPLATES
from certiflight.units import Q_

G, R = 9.80665, 287.05287
ITEMS = generate(6, 1, set())
SI = {"h": "m", "V": "m/s", "rho": "kg/m**3", "m": "kg", "S": "m**2", "c": "kg/(N*s)", "m0": "kg", "mf": "kg", "mp": "kg", "F": "N",
      "d": "m", "L": "m", "E": "Pa", "P": "N", "b": "m", "w": "N/m", "p": "Pa", "r": "m", "t": "m", "T": "N", "D": "N", "phi": "rad",
      "Isp": "s", "dv": "m/s", "alpha": "1/K", "dT": "K", "bsfc": "kg/J"}  # fmt: skip
Y = {"isa_density": "kg/m**3", "isa_pressure": "Pa", "breguet_jet_range": "m", "breguet_prop_range": "m", "jet_endurance": "s",
     "level_turn_radius": "m", "level_turn_rate": "rad/s", "glide_range": "m", "rod_elongation": "m", "cantilever_tip_deflection": "m",
     "drag_level_flight": "N", "propellant_for_delta_v": "kg", "speed_of_sound": "m/s", "mach_to_tas": "m/s", "stall_speed": "m/s",
     "rate_of_climb": "m/s", "rocket_delta_v": "m/s", "dynamic_pressure": "Pa", "simply_supported_bending_stress": "Pa",
     "thermal_stress": "Pa", "bolt_shear_stress": "Pa", "thin_wall_hoop_stress": "Pa"}  # fmt: skip


def temp(h):
    return 288.15 - 0.0065 * h if h < 11000 else 216.65


def rho(h):
    T, k = temp(h), G / (R * 0.0065)
    p = (
        101325 * (T / 288.15) ** k
        if h < 11000
        else 101325 * (216.65 / 288.15) ** k * math.exp(-G * (h - 11000) / (R * 216.65))
    )
    return p / (R * T)


def alt_from_pressure(p):
    p11 = 101325 * (216.65 / 288.15) ** (G / (R * 0.0065))
    if p > p11:
        return (1 - (p / 101325) ** (R * 0.0065 / G)) * 288.15 / 0.0065
    return 11000 + R * 216.65 / G * math.log(p11 / p)


def alt_from_density(d):
    d11 = rho(11000)
    if d > d11:
        return (1 - (d / 1.2250) ** (1 / (G / (R * 0.0065) - 1))) * 288.15 / 0.0065
    return 11000 + R * 216.65 / G * math.log(d11 / d)


def reynolds_speed(q):
    T = temp(q.h)
    return q.y * 1.458e-6 * T**1.5 / (T + 110.4) / (rho(q.h) * q.c)


def cd0(q):
    qs = 0.5 * q.rho * q.V**2 * q.S
    return q.y / qs - (q.m * G / qs) ** 2 / (math.pi * q.e * q.AR)


HAND = {
    "isa_density": lambda q: alt_from_density(q.y),
    "isa_pressure": lambda q: alt_from_pressure(q.y),
    "speed_of_sound": lambda q: (288.15 - q.y**2 / (1.4 * R)) / 0.0065,
    "mach_to_tas": lambda q: q.y / math.sqrt(1.4 * R * temp(q.h)),
    "dynamic_pressure": lambda q: math.sqrt(2 * q.y / q.rho),
    "lift_coefficient_cruise": lambda q: math.sqrt(2 * q.m * G / (rho(q.h) * q.S * q.y)),
    "stall_speed": lambda q: 2 * q.m * G / (rho(q.h) * q.S * q.y**2),
    "drag_level_flight": cd0,
    "max_lift_to_drag": lambda q: math.pi * q.e * q.AR / (4 * q.y**2),
    "reynolds_number": reynolds_speed,
    "breguet_jet_range": lambda q: q.m0 * (1 - math.exp(-q.y * q.c * G / (q.V * q.LD))),
    "breguet_prop_range": lambda q: q.y * q.bsfc * G / (q.eta * math.log(q.m0 / (q.m0 - q.mf))),
    "jet_endurance": lambda q: q.m0 * (1 - math.exp(-q.y * q.c * G / q.LD)),
    "level_turn_radius": lambda q: math.atan(q.V**2 / (G * q.y)),
    "level_turn_rate": lambda q: G * math.tan(q.phi) / q.y,
    "rate_of_climb": lambda q: q.D + q.y * q.m * G / q.V,
    "glide_range": lambda q: q.y / q.h,
    "rod_elongation": lambda q: math.sqrt(4 * q.F * q.L / (math.pi * q.E * q.y)),
    "cantilever_tip_deflection": lambda q: (4 * q.P * q.L**3 / (q.E * q.b * q.y)) ** (1 / 3),
    "simply_supported_bending_stress": lambda q: q.y * 4 * q.b * q.h**2 / (3 * q.L**2),
    "thermal_stress": lambda q: q.y / (q.E * q.alpha),
    "bolt_shear_stress": lambda q: math.sqrt(4 * q.F / (q.n * math.pi * q.y)),
    "thin_wall_hoop_stress": lambda q: q.p * q.r / q.y,
    "rocket_delta_v": lambda q: q.y / (G * math.log(q.m0 / (q.m0 - q.mp))),
    "propellant_for_delta_v": lambda q: q.y / (1 - math.exp(-q.dv / (q.Isp * G))),
}


class NS(dict):
    __getattr__ = dict.__getitem__


def test_every_trained_type_has_a_spec():
    assert set(SPEC) == set(TRAIN_TEMPLATES) == set(HAND)
    for tid, s in SPEC.items():
        names = {p.name for p in TRAIN_TEMPLATES[tid].params}
        for text in s.reworded:
            assert all("{" + n + "}" in text for n in names), (tid, text)
        for text in s.inverse:
            assert all("{" + n + "}" in text for n in names - {s.unknown} | {"y"}), (tid, text)
            assert "{" + s.unknown + "}" not in text


@pytest.mark.parametrize("item", [i for i in ITEMS if i["tags"] == ["form:inverse"]], ids=lambda i: i["id"])
def test_inverse_reference_matches_the_formula_written_by_hand(item):
    q = NS()
    for k, g in item["given"].items():
        unit = Y.get(item["template"], "dimensionless") if k == "y" else SI.get(k, "dimensionless")
        if k == "c" and item["template"] == "reynolds_number":
            unit = "m"  # chord, not fuel consumption
        q[k] = Q_(g["value"], g["unit"]).m_as(unit)
    got = Q_(item["answer"]["value"], item["answer"]["unit"]).m_as(
        SI.get(SPEC[item["template"]].unknown, "dimensionless")
    )
    assert got == pytest.approx(HAND[item["template"]](q), rel=2e-4)
    assert item["answer"]["text"].split()[0] not in item["question"].split()


def test_forms_share_the_problem():
    assert len(ITEMS) == 6 * 25 * len(FORMS)
    for k in range(0, len(ITEMS), 4):
        direct, reworded, extra, _ = ITEMS[k : k + 4]
        assert direct["answer"] == reworded["answer"] == extra["answer"]
        assert extra["question"].endswith(direct["question"]) and extra["question"] != direct["question"]
        assert all(g["text"] in reworded["question"] for g in direct["given"].values())
    assert "{" not in "".join(i["question"] for i in ITEMS)


def test_deterministic_and_excludes_seen_questions():
    again = generate(2, 1, set())
    assert again == generate(2, 1, set())
    from certiflight.generate import _qhash

    seen = {_qhash(random.Random(0).choice(again)["question"])}
    assert not seen & {_qhash(i["question"]) for i in generate(2, 1, set(seen))}
