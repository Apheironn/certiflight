import math
import random
import re
from types import SimpleNamespace

import pytest

from certiflight import gasdynamics as gd
from certiflight.templates import ALL_TEMPLATES, instantiate
from certiflight.templates.syllabus import NEW_ALL, NEW_CHAINS_TEST, NEW_CHAINS_TRAIN, NEW_CHAINS_VAL, NEW_SINGLE
from certiflight.templates.worked import WORKED, fields, worked_solution
from certiflight.units import Q_, fmt_sig
from certiflight.verify import check

HELPERS = {**vars(math), "g0": 9.80665, "R": 287.05287, "gamma": 1.4, "T0": 288.15, "p0": 101325.0}


def run(solution: str) -> str:
    """Output of a worked program. These programs are ours, so they run in this process, with the names the sandbox defines."""
    printed: list[str] = []
    code = re.search(r"```python\n(.*?)```", solution, re.S).group(1)
    scope = {**HELPERS, "print": printed.append}
    exec(code, scope)
    assert len(printed) == 1
    return printed[0]


def test_registry():
    assert not set(NEW_ALL) & set(ALL_TEMPLATES)
    assert set(NEW_ALL) == set(WORKED)
    groups = (NEW_SINGLE, NEW_CHAINS_TRAIN, NEW_CHAINS_VAL, NEW_CHAINS_TEST)
    assert sum(map(len, groups)) == len(NEW_ALL)
    # the four held-out types of version 1 must stay out of training
    text = " ".join(p.lower() for t in NEW_ALL.values() for p in t.phrasings)
    assert "buckling" not in text and "cabin" not in text and "stall" not in text and "bank" not in text


@pytest.mark.parametrize("tid", sorted(NEW_ALL))
def test_worked_program_agrees_with_the_reference(tid):
    """Two calculations of every answer: pint quantities in `solve`, plain SI floats in the worked program."""
    t = NEW_ALL[tid]
    names = {p.name for p in t.params}
    assert len(t.phrasings) == 4 and all(fields(ph) == names for ph in t.phrasings)
    for k in range(16):
        item = instantiate(t, random.Random(k), mixed_units=k % 2 == 1)
        value = item["answer"]["value"]
        assert math.isfinite(value) and value > 0 and "{" not in item["question"], item
        out = run(worked_solution(tid, item["given"], item["answer"]["unit"]))
        res = check(out, item)
        assert res.correct and res.unit_as_requested and res.rel_error < 2e-4, (item["question"], out, item["answer"])
        unit = item["answer"]["unit_display"]
        assert not check(f"ANSWER: {fmt_sig(value * 1.03, 6)} {unit}".rstrip(), item).correct


def _ns(**kw):
    return SimpleNamespace(**{k: Q_(*v) if isinstance(v, tuple) else Q_(v, "dimensionless") for k, v in kw.items()})


def test_textbook_values():
    """Numbers from standard tables, so that an error shared by both calculations is found."""
    assert gd.shock_p(2) == pytest.approx(4.5)
    assert gd.shock_m2(2) == pytest.approx(0.5774, abs=1e-4)
    assert gd.shock_t(2) == pytest.approx(1.6875, abs=1e-4)
    assert gd.shock_pt(2) == pytest.approx(0.7209, abs=1e-4)
    assert gd.area_ratio(2) == pytest.approx(1.6875, abs=1e-4)
    assert gd.p_ratio(2) == pytest.approx(7.824, abs=1e-3)
    assert math.degrees(gd.prandtl_meyer(2)) == pytest.approx(26.38, abs=0.01)
    assert gd.choked_flux() == pytest.approx(0.6847, abs=1e-4)
    assert math.degrees(gd.deflection(3, math.radians(37.76))) == pytest.approx(20, abs=0.05)

    def solve(tid, unit, **kw):
        return NEW_ALL[tid].solve(_ns(**kw)).to(unit).magnitude

    assert solve("circular_orbit_speed", "km/s", h=(400, "km")) == pytest.approx(7.669, abs=1e-3)
    assert solve("orbital_period", "min", hp=(400, "km"), ha=(400, "km")) == pytest.approx(92.56, abs=0.05)
    assert solve("altitude_from_period", "km", Tp=(86164, "s")) == pytest.approx(35786, abs=5)
    assert solve("escape_speed", "km/s", mu=(398600, "km**3/s**2"), Rp=(6378, "km")) == pytest.approx(11.18, abs=0.01)
    assert solve("hohmann_total_delta_v", "km/s", h1=(300, "km"), h2=(35786, "km")) == pytest.approx(3.893, abs=0.01)
    assert solve("fanno_choking_length", "m", M1=0.5, D=(1, "m"), f=1) == pytest.approx(1.0691, abs=1e-3)
    assert solve("rayleigh_maximum_heat", "J/kg", M1=0.5, T1=(1000, "K")) == pytest.approx(1005 * 1050 * (1 / 0.69136 - 1), rel=1e-3)
    assert solve("pitot_pressure_in_supersonic_flow", "kPa", p1=(1, "kPa"), M1=2) == pytest.approx(5.640, abs=1e-3)
    assert solve("normal_shock_total_pressure", "kPa", pt1=(1, "kPa"), M1=3) == pytest.approx(0.3283, abs=1e-4)
    assert solve("oblique_shock_exit_mach", "dimensionless", M1=3, beta=(37.76, "deg")) == pytest.approx(1.994, abs=5e-3)
    assert solve("expansion_fan_mach", "dimensionless", M1=1.5, th=(20, "deg")) == pytest.approx(2.207, abs=2e-3)
    assert solve("mach_cone_distance", "km", h=(10, "km"), M=2) == pytest.approx(17.32, abs=0.01)
    assert solve("brayton_efficiency", "dimensionless", rp=10, gamma=1.4) == pytest.approx(0.482, abs=1e-3)
    assert solve("natural_frequency", "Hz", k=(39.478, "N/m"), m=(1, "kg")) == pytest.approx(1, abs=1e-3)
    assert solve("equivalent_airspeed", "m/s", V=(200, "m/s"), h=(10_000, "m")) == pytest.approx(200 * math.sqrt(0.4127 / 1.225), abs=0.1)  # geopotential altitude
    assert solve("pressure_altitude", "m", p=(26.436, "kPa")) == pytest.approx(10_000, abs=5)
