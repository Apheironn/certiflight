import pytest

from certiflight.verify import check, extract_answer, normalize_unit, parse_number


def item(value, unit, rtol=0.01):
    return {"answer": {"value": value, "unit": unit, "rtol": rtol}}


RANGE = item(5432.1, "km")


@pytest.mark.parametrize(
    "response",
    [
        "ANSWER: 5432 km",
        "blah\nANSWER: 5,432 km",
        "ANSWER: 5.43e3 km",
        "ANSWER: 5.43 x 10^3 km",
        "ANSWER: 5.43 × 10³ km",
        "ANSWER: $5.43 \\times 10^{3}$ km",
        "Answer: **5432 km**",
        "ANSWER: 5432 km.",
        "ANSWER: ≈ 5432 km",
        "ANSWER: 5432km",
    ],
)
def test_formats_accepted(response):
    res = check(response, RANGE)
    assert res.correct, (response, res)
    assert res.unit_as_requested


def test_other_compatible_unit_is_correct_but_flagged():
    res = check("ANSWER: 2933 nmi", RANGE)
    assert res.correct and not res.unit_as_requested
    res = check("ANSWER: 2933 NM", RANGE)
    assert res.correct and res.unit_given == "nmi"


def test_last_answer_line_wins():
    assert check("ANSWER: 1 km\n...\nANSWER: 5432 km", RANGE).correct
    assert not check("ANSWER: 5432 km\n...\nANSWER: 1 km", RANGE).correct


@pytest.mark.parametrize(
    "response, reason",
    [
        ("The range is 5432 km.", "no_answer"),
        ("ANSWER: about five thousand km", "bad_number"),
        ("ANSWER: 5432 furlongz", "bad_unit"),
        ("ANSWER: 5432 kg", "dim_mismatch"),
        ("ANSWER: 6000 km", "wrong_value"),
        ("ANSWER: 5432 km or 6000 km", "bad_unit"),
    ],
)
def test_failures(response, reason):
    res = check(response, RANGE)
    assert not res.correct and res.reason == reason, res


def test_missing_unit_policy():
    res = check("ANSWER: 5432", RANGE)
    assert res.correct and res.unit_missing
    assert not check("ANSWER: 5432", RANGE, assume_requested_unit=False).correct


def test_dimensionless_and_special_units():
    assert check("ANSWER: 0.512", item(0.5123, "dimensionless")).correct
    assert check("ANSWER: 2.31e7", item(2.31e7, "dimensionless", rtol=0.02)).correct
    assert check("ANSWER: 1.07 kg/m³", item(1.0687, "kg/m**3")).correct
    assert check("ANSWER: 1.07 kg/m^3", item(1.0687, "kg/m**3")).correct
    assert check("ANSWER: 5.6 °/s", item(5.62, "deg/s")).correct
    assert check("ANSWER: 1250 ft/min", item(1250, "ft/min")).correct
    assert check("ANSWER: 1250 fpm", item(1250, "ft/min")).correct
    assert check("ANSWER: 245 kts", item(245.3, "kt")).correct
    assert check("ANSWER: 0.36 in", item(0.36, "inch")).correct
    assert check("ANSWER: 0.6 lb/(lbf·h)", item(17.0, "mg/(N*s)")).correct
    assert check("ANSWER: 7.5 h", item(7.5, "h")).correct


def test_helpers():
    assert extract_answer("x\nANSWER: 3 m\n") == "3 m"
    assert parse_number("1.5e-3 m") == (1.5e-3, "m")
    assert normalize_unit("m²") == "m**2"
    assert normalize_unit("kts") == "kt"


# Formats seen in the first Qwen3-1.7B baseline run.
def test_answer_line_after_final_answer_heading():
    assert check("### Final Answer:\nANSWER: 5432 km", RANGE).correct
    assert check("**Final answer:**\n\nANSWER: 5432 km", RANGE).correct
    assert check("**ANSWER:** 5432 km", RANGE).correct
    assert check("- ANSWER: 5432 km", RANGE).correct
    # "answer" inside a sentence is not an answer line
    assert check("The answer: is below\nANSWER: 5432 km", RANGE).correct
    assert check("so the final answer is 6000 km", RANGE).reason == "no_answer"


@pytest.mark.parametrize("raw", ["ANSWER: 2.083 <unit>", "ANSWER: 5432 <unit> km", "ANSWER: <number> <unit>",
                                 "ANSWER: <not possible>"])
def test_placeholder_is_its_own_failure(raw):
    res = check(raw, RANGE)
    assert not res.correct and res.reason == "placeholder"


def test_dimensionless_answer_is_not_missing_a_unit():
    # Bug found in stage 2: correct dimensionless answers were flagged unit_missing and dropped from distillation.
    res = check("ANSWER: 15.85", item(15.85, "dimensionless"))
    assert res.correct and not res.unit_missing and res.unit_as_requested
