"""Solve and check free-text problems with a served model, by sampling several solutions and voting.

At use time there is no reference answer, so nothing here is verified in the sense of `verify.check`. The only
evidence is how many independent samples reach the same value. How often a given level of agreement is right is
measured on data with references (`reports/v2_stage6_release.md`) and must be read with the limits described there.

In code mode the answer of a sample is what its program prints; the program runs in `certiflight.sandbox`.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from .prompts import CODE_MODES, build_messages
from .sandbox import extract_code, run_code, strip_thinking
from .verify import _PLACEHOLDER_RE, _clean, _parse_unit, extract_answer, normalize_unit, parse_number

RTOL = 0.01  # the tolerance the data set uses
MAJORITY = 0.5  # `check` gives a verdict only if more than this share of the samples agree with each other

CompleteFn = Callable[[list[dict[str, str]], int], tuple[list[tuple[str, str]], int]]


def parse_quantity(raw: str) -> Any | None:
    """'12.4 kN' -> a pint quantity; None if the number or the unit cannot be read."""
    if _PLACEHOLDER_RE.search(raw):
        return None
    parsed = parse_number(_clean(raw))
    if parsed is None:
        return None
    units = _parse_unit(normalize_unit(parsed[1]))
    return None if units is None else parsed[0] * units


def same(a: Any, b: Any, rtol: float = RTOL) -> bool:
    if a.dimensionality != b.dimensionality:
        return False
    x, y = a.to_base_units().magnitude, b.to_base_units().magnitude
    return abs(x - y) <= rtol * max(abs(x), abs(y))


@dataclass
class Vote:
    samples: int
    votes: int  # size of the largest group of samples with the same value
    answer: str | None  # as written by the sample in the middle of that group
    quantity: Any | None
    solution: str | None  # the full text of that sample

    @property
    def agreement(self) -> float:
        return self.votes / self.samples if self.samples else 0.0


def vote(texts: list[str], outputs: list[str] | None = None) -> Vote:
    """Group the final answers by value and return the largest group. Unreadable samples count as votes for nothing.

    The answers are read from `outputs` (what the programs printed) if given, else from the texts themselves.
    """
    parsed = []
    for text, output in zip(texts, texts if outputs is None else outputs, strict=True):
        raw = extract_answer(strip_thinking(output))
        q = parse_quantity(raw) if raw else None
        if q is not None:
            parsed.append((q, raw, text))
    best: list[tuple[Any, str, str]] = []
    for q, _, _ in parsed:
        group = [p for p in parsed if same(q, p[0])]
        if len(group) > len(best):
            best = group
    if not best:
        return Vote(len(texts), 0, None, None, None)
    best = sorted(best, key=lambda p: p[0].to_base_units().magnitude)
    q, raw, text = best[len(best) // 2]
    return Vote(len(texts), len(best), _clean(raw), q, strip_thinking(text).strip())


def _run(text: str, mode: str) -> str:
    code = extract_code(text)
    return "" if code is None else run_code(code, mode=mode).stdout


def ask(problem: str, complete: CompleteFn, n: int, mode: str = "cot") -> Vote:
    """Sample n solutions and vote."""
    texts = [text for text, _ in complete(build_messages({"question": problem}, mode), n)[0]]
    if mode not in CODE_MODES:
        return vote(texts)
    with ThreadPoolExecutor(min(8, max(1, len(texts)))) as pool:  # programs run in their own processes
        return vote(texts, list(pool.map(lambda t: _run(t, mode), texts)))


def solve(problem: str, complete: CompleteFn, n: int = 8, mode: str = "cot") -> dict[str, Any]:
    v = ask(problem, complete, n, mode)
    return {"answer": v.answer, "votes": v.votes, "samples": v.samples, "solution": v.solution}


def check_answer(problem: str, answer: str, complete: CompleteFn, n: int = 8, mode: str = "cot") -> dict[str, Any]:
    """Compare a proposed answer with the model's own majority answer.

    verdict: "agrees", "disagrees", "inconclusive" (no majority among the samples) or "unreadable" (the proposed answer).
    """
    given = parse_quantity(answer)
    if given is None:
        return {"verdict": "unreadable", "model_answer": None, "votes": 0, "samples": 0}
    v = ask(problem, complete, n, mode)
    if v.agreement <= MAJORITY:
        verdict = "inconclusive"
    else:
        verdict = "agrees" if same(given, v.quantity) else "disagrees"
    return {"verdict": verdict, "model_answer": v.answer, "votes": v.votes, "samples": v.samples}
