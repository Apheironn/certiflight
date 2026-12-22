import math
import random
import re
from types import SimpleNamespace

import pytest

from certiflight.templates import ALL_TEMPLATES, HELDOUT_TEMPLATES, TRAIN_TEMPLATES, instantiate, solve_from_given
from certiflight.units import Q_, fmt_sig
from certiflight.verify import check

N_SAMPLES = 40


def test_registry_sizes():
    assert len(TRAIN_TEMPLATES) >= 20
    assert len(HELDOUT_TEMPLATES) >= 4
    for t in HELDOUT_TEMPLATES.values():
        assert t.tags and t.tags[0] in {"composition", "novel_formula"}


@pytest.mark.parametrize("tid", sorted(ALL_TEMPLATES))
def test_every_phrasing_uses_every_param(tid):
    t = ALL_TEMPLATES[tid]
    names = {p.name for p in t.params}
    for ph in t.phrasings:
        assert set(re.findall(r"\{(\w+)\}", ph)) == names, (tid, ph)


@pytest.mark.parametrize("tid", sorted(ALL_TEMPLATES))
@pytest.mark.parametrize("mixed", [False, True])
def test_samples_are_consistent_and_verifiable(tid, mixed):
    t = ALL_TEMPLATES[tid]
    for k in range(N_SAMPLES):
        item = instantiate(t, random.Random(k), mixed_units=mixed)
        ans = item["answer"]
        assert math.isfinite(ans["value"]) and ans["value"] > 0, item
        assert "{" not in item["question"] and "}" not in item["question"]
        # The stored answer must follow from the values as displayed.
        assert solve_from_given(t, item["given"], ans["unit"]) == pytest.approx(ans["value"], rel=1e-12)
        # A perfect response passes the verifier, in the requested unit...
        unit = "" if ans["unit"] == "dimensionless" else ans["unit_display"]
        good = f"Some reasoning.\nANSWER: {fmt_sig(ans['value'], 6)} {unit}".rstrip()
        res = check(good, item)
        assert res.correct and res.unit_as_requested, (good, res)
        # ...and a 5 % error fails.
        bad = f"ANSWER: {fmt_sig(ans['value'] * 1.05, 6)} {unit}".rstrip()
        assert not check(bad, item).correct
        if not mixed:
            assert item["unit_mode"] == "canonical"


def _ns(**kw):
    return SimpleNamespace(**{k: Q_(*v) if isinstance(v, tuple) else Q_(v, "dimensionless") for k, v in kw.items()})


def test_hand_computed_values():
    T = ALL_TEMPLATES
    # Level turn: r = V^2 / (g tan(phi))
    r = T["level_turn_radius"].solve(_ns(V=(100, "m/s"), phi=(45, "deg"))).m_as("m")
    assert r == pytest.approx(100**2 / 9.80665, rel=1e-9)
    # Breguet jet range
    R = T["breguet_jet_range"].solve(
        _ns(V=(230, "m/s"), c=(17, "mg/(N*s)"), LD=18, m0=(200_000, "kg"), mf=(50_000, "kg"))
    ).m_as("km")
    assert R == pytest.approx(230 / (17e-6 * 9.80665) * 18 * math.log(200 / 150) / 1000, rel=1e-9)
    # Max L/D
    ld = T["max_lift_to_drag"].solve(_ns(AR=8, e=0.8, CD0=0.02)).m_as("dimensionless")
    assert ld == pytest.approx(0.5 * math.sqrt(math.pi * 0.8 * 8 / 0.02), rel=1e-9)
    # Cantilever tip deflection
    d = T["cantilever_tip_deflection"].solve(
        _ns(P=(1, "kN"), L=(1, "m"), b=(50, "mm"), h=(50, "mm"), E=(70, "GPa"))
    ).m_as("mm")
    assert d == pytest.approx(9.142857, rel=1e-6)
    # Rocket equation
    dv = T["rocket_delta_v"].solve(_ns(Isp=(300, "s"), m0=(1000, "kg"), mp=(600, "kg"))).m_as("m/s")
    assert dv == pytest.approx(300 * 9.80665 * math.log(2.5), rel=1e-9)
    # Euler buckling of a tube
    I = math.pi * (0.05**4 - 0.046**4) / 64  # noqa: E741
    P = T["euler_buckling_tube"].solve(_ns(L=(1, "m"), do=(50, "mm"), t=(2, "mm"), E=(70, "GPa"))).m_as("N")
    assert P == pytest.approx(math.pi**2 * 70e9 * I, rel=1e-9)
    # Turn rate in deg/s
    w = T["level_turn_rate"].solve(_ns(V=(100, "m/s"), phi=(30, "deg"))).m_as("deg/s")
    assert w == pytest.approx(math.degrees(9.80665 * math.tan(math.radians(30)) / 100), rel=1e-9)


_SI = {  # written out by hand, independent of pint
    "dimensionless": 1.0, "kg": 1.0, "lb": 0.45359237, "m/s": 1.0, "kt": 1852 / 3600, "km/h": 1 / 3.6,
    "mg/(N*s)": 1e-6, "lb/(lbf*h)": 1 / (9.80665 * 3600), "kg/(kW*h)": 1 / 3.6e6,
    "lb/(hp*h)": 0.45359237 / (745.69987 * 3600), "km": 1000.0, "nmi": 1852.0, "h": 3600.0, "min": 60.0,
}


@pytest.mark.parametrize("tid", ["breguet_jet_range", "breguet_prop_range", "jet_endurance"])
def test_breguet_references_match_plain_float_calculation(tid):
    """The teacher solves < 10 % of these; this shows that the references, not the teacher, are right."""
    for k in range(N_SAMPLES):
        item = instantiate(ALL_TEMPLATES[tid], random.Random(k), mixed_units=k % 2 == 1)
        x = {name: v["value"] * _SI[v["unit"]] for name, v in item["given"].items()}
        value = x["LD"] * math.log(x["m0"] / (x["m0"] - x["mf"])) / 9.80665
        if tid == "breguet_jet_range":
            value *= x["V"] / x["c"]
        elif tid == "jet_endurance":
            value /= x["c"]
        else:
            value *= x["eta"] / x["bsfc"]
        assert value / _SI[item["answer"]["unit"]] == pytest.approx(item["answer"]["value"], rel=1e-7)
