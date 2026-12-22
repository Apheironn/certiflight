"""Declarative problem templates.

A template defines its input parameters (with sampling ranges in a canonical
unit and optional alternative display units), several phrasings, the unit(s)
the answer may be requested in, and a reference `solve` function written with
pint quantities.

Key invariant: the answer is computed from the values *exactly as displayed* in
the question (after rounding to significant figures), so a perfect solver
reading the question can always reach the stored answer.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from ..units import Q_, display_unit, fmt_sig, render_quantity

Bound = float | Callable[[dict[str, float]], float]


@dataclass(frozen=True)
class Param:
    """One input of a problem.

    lo/hi are in `unit` (the canonical unit). They may be callables that get the
    canonical magnitudes of the parameters sampled before this one, which is how
    correlated inputs (e.g. wing area scaled to aircraft mass) are expressed.
    """

    name: str
    lo: Bound
    hi: Bound
    unit: str
    alt_units: tuple[str, ...] = ()
    sig: int = 3
    log: bool = False
    integer: bool = False


@dataclass(frozen=True)
class Template:
    id: str
    family: str
    difficulty: int  # 1 = one formula, 2 = two or three steps, 3 = composite
    params: tuple[Param, ...]
    phrasings: tuple[str, ...]
    answer_name: str
    answer_units: tuple[str, ...]  # first entry is the canonical answer unit
    solve: Callable[[SimpleNamespace], Any]
    valid: Callable[[SimpleNamespace], bool] | None = None
    rtol: float = 0.01
    tags: tuple[str, ...] = ()

    def answer_instruction(self, unit: str) -> str:
        if unit == "dimensionless":
            return f"Give the {self.answer_name} as a dimensionless number."
        return f"Give the {self.answer_name} in {display_unit(unit)}."


class SamplingError(RuntimeError):
    pass


def _resolve(b: Bound, ctx: dict[str, float]) -> float:
    return b(ctx) if callable(b) else float(b)


def _sample_value(p: Param, rng: random.Random, ctx: dict[str, float]) -> float:
    lo, hi = _resolve(p.lo, ctx), _resolve(p.hi, ctx)
    if hi < lo:
        lo, hi = hi, lo
    if p.integer:
        return float(rng.randint(int(math.ceil(lo)), int(math.floor(hi))))
    if p.log:
        return math.exp(rng.uniform(math.log(lo), math.log(hi)))
    return rng.uniform(lo, hi)


def instantiate(
    t: Template,
    rng: random.Random,
    mixed_units: bool,
    alt_unit_prob: float = 0.5,
    max_attempts: int = 500,
) -> dict[str, Any]:
    """Draw one concrete problem from a template. Deterministic given `rng`."""
    for _ in range(max_attempts):
        ctx: dict[str, float] = {}  # canonical magnitudes of displayed values
        values: dict[str, Any] = {}
        given: dict[str, dict[str, Any]] = {}
        converted = False
        for p in t.params:
            x = _sample_value(p, rng, ctx)
            unit = p.unit
            if mixed_units and p.alt_units and rng.random() < alt_unit_prob:
                unit = rng.choice(p.alt_units)
            mag = Q_(x, p.unit).to(unit).magnitude
            text = str(int(round(mag))) if p.integer else fmt_sig(mag, p.sig)
            shown = float(text)
            q = Q_(shown, unit)
            values[p.name] = q
            ctx[p.name] = q.to(p.unit).magnitude
            given[p.name] = {"value": shown, "unit": unit, "text": render_quantity(text, unit)}
            converted |= unit != p.unit

        ns = SimpleNamespace(**values)
        try:
            if t.valid is not None and not t.valid(ns):
                continue
            ans_unit = t.answer_units[0]
            if mixed_units and len(t.answer_units) > 1 and rng.random() < alt_unit_prob:
                ans_unit = rng.choice(t.answer_units[1:])
            answer = t.solve(ns).to(ans_unit).magnitude
        except (ValueError, ZeroDivisionError, OverflowError):
            continue
        if not math.isfinite(answer) or answer == 0:
            continue
        converted |= ans_unit != t.answer_units[0]

        phrasing_idx = rng.randrange(len(t.phrasings))
        body = t.phrasings[phrasing_idx].format(**{k: g["text"] for k, g in given.items()})
        question = f"{body} {t.answer_instruction(ans_unit)}"
        return {
            "template": t.id,
            "family": t.family,
            "difficulty": t.difficulty + (1 if converted else 0),
            "unit_mode": "mixed" if converted else "canonical",
            "phrasing": phrasing_idx,
            "question": question,
            "given": given,
            "answer": {
                "value": answer,
                "unit": ans_unit,
                "unit_display": display_unit(ans_unit),
                "text": render_quantity(fmt_sig(answer, 4), ans_unit),
                "rtol": t.rtol,
            },
            "tags": list(t.tags),
        }
    raise SamplingError(f"template {t.id!r}: no valid sample after {max_attempts} attempts")


def solve_from_given(t: Template, given: dict[str, dict[str, Any]], unit: str) -> float:
    """Recompute the reference answer from a stored item's `given` block."""
    ns = SimpleNamespace(**{k: Q_(g["value"], g["unit"]) for k, g in given.items()})
    return t.solve(ns).to(unit).magnitude
