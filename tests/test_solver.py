import pytest

from certiflight.solver import check_answer, parse_quantity, same, solve, vote


def _model(*answers):
    """A fake completion function that returns one text per answer, whatever the problem."""
    seen = []

    def complete(messages, n):
        seen.append((messages, n))
        return [(f"Working.\n\nANSWER: {a}" if a is not None else "I do not know.", "stop") for a in answers], 10

    complete.seen = seen
    return complete


@pytest.mark.parametrize("raw, magnitude, unit", [
    ("12.4 kN", 12400, "N"), ("3.07 × 10⁻⁴ slug/ft³", 0.1582, "kg/m**3"), ("0.512", 0.512, "dimensionless"),
])
def test_parse_quantity(raw, magnitude, unit):
    assert parse_quantity(raw).to(unit).magnitude == pytest.approx(magnitude, rel=1e-3)


@pytest.mark.parametrize("raw", ["about ten", "5 <unit>", "5 blorps"])
def test_parse_quantity_unreadable(raw):
    assert parse_quantity(raw) is None


def test_same_converts_units_and_respects_dimensions():
    assert same(parse_quantity("1 km"), parse_quantity("1000 m"))
    assert not same(parse_quantity("1 km"), parse_quantity("1020 m"))
    assert not same(parse_quantity("1 km"), parse_quantity("1000 s"))


def test_vote_groups_equal_values_in_different_units():
    v = vote([f"ANSWER: {a}" for a in ("10 km", "10000 m", "7 km", "5.4 nmi")] + ["no answer line"])
    assert (v.votes, v.samples) == (3, 5)
    assert v.quantity.to("km").magnitude == pytest.approx(10, rel=0.01)


def test_vote_without_any_readable_answer():
    v = vote(["nothing", "ANSWER: ?"])
    assert (v.votes, v.samples, v.answer, v.agreement) == (0, 2, None, 0.0)


def test_solve_uses_the_frozen_prompt_and_returns_a_majority_solution():
    model = _model("5 kN", "5.01 kN", "9 kN", None)
    out = solve("What is the drag?", model, n=4)
    assert (out["votes"], out["samples"]) == (2, 4)
    assert out["answer"] in ("5 kN", "5.01 kN") and out["answer"] in out["solution"]
    messages, n = model.seen[0]
    assert n == 4 and messages[1] == {"role": "user", "content": "What is the drag?"}
    assert "ANSWER:" in messages[0]["content"]


@pytest.mark.parametrize("answer, samples, verdict", [
    ("5000 N", ("5 kN", "5 kN", "5 kN", "9 kN"), "agrees"),
    ("6 kN", ("5 kN", "5 kN", "5 kN", "9 kN"), "disagrees"),
    ("5 km", ("5 kN", "5 kN", "5 kN", "9 kN"), "disagrees"),
    ("5 kN", ("5 kN", "5 kN", "7 kN", "9 kN"), "inconclusive"),
    ("five", ("5 kN",), "unreadable"),
])
def test_check_answer(answer, samples, verdict):
    assert check_answer("What is the drag?", answer, _model(*samples), n=len(samples))["verdict"] == verdict


def _program(body):
    return f"Plan: divide.\n```python\n{body}\n```\nThis prints ANSWER: 1 kN"


def test_code_mode_votes_on_what_the_programs_print():
    right = _program('print(f"ANSWER: {g0 * 1000 / 1000:.6g} kN")')

    def complete(messages, n):
        complete.system = messages[0]["content"]
        return [(t, "stop") for t in (right, right, _program("print(1 / 0)"), "ANSWER: 1 kN")], 10

    out = solve("Weight of 1000 kg in kN?", complete, n=4, mode="code_si")
    assert (out["answer"], out["votes"], out["samples"]) == ("9.80665 kN", 2, 4)  # text outside the program never counts
    assert "```python" in out["solution"] and "python" in complete.system
    assert check_answer("Weight?", "9.81 kN", lambda m, n: ([(right, "stop")] * 4, 1), n=4, mode="code_si")["verdict"] == "agrees"
