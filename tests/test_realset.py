import json
from pathlib import Path

import pytest

from certiflight.realset import build_item
from certiflight.units import Q_
from certiflight.verify import check

INDEX = json.loads((Path(__file__).parent.parent / "real" / "gate_index.json").read_text(encoding="utf-8"))


def item(ranges, unit="dimensionless", decimals=None):
    return {"answer": {"value": sum(ranges[0]) / 2, "unit": unit, "ranges": ranges, "decimals": decimals}}


@pytest.mark.parametrize("response,ok", [
    ("ANSWER: 0.34", False), ("ANSWER: 0.3466", True), ("ANSWER: 0.35", True), ("ANSWER: 0.356", False)])
def test_value_is_rounded_as_the_exam_asks(response, ok):
    assert check(response, item([[0.35, 0.35]], decimals=2)).correct is ok


def test_two_ranges_units_and_zero():
    two = item([[264, 264], [833, 835]], "N*s/m", 0)
    assert check("ANSWER: 834.3 N·s/m", two).correct and check("ANSWER: 264 kg/s", two).correct
    assert not check("ANSWER: 500 N·s/m", two).correct
    assert check("ANSWER: 7758 m/s", item([[7.75, 7.77]], "km/s", 2)).correct
    zero = item([[0, 0]], "percent", 0)
    assert check("ANSWER: 0 %", zero).correct and not check("ANSWER: 1.2 %", zero).correct
    assert check("ANSWER: -5.2 deg", item([[-5.5, -5.0]], "deg", 1)).correct


def test_index_is_complete_and_carries_no_question_text():
    assert len({e["id"] for e in INDEX}) == len(INDEX) == 133
    for e in INDEX:
        assert set(e) == {"id", "year", "paper", "unit", "decimals", "covered", "ranges"}
        Q_(1.0, e["unit"])
        assert all(lo <= hi for lo, hi in e["ranges"])
        lo, hi = e["ranges"][0]
        built = build_item(e, "Text.")
        assert check(f"ANSWER: {(lo + hi) / 2} {e['unit']}", built).correct, e["id"]
