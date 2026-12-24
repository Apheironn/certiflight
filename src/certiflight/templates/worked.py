"""Templates with a worked solution, for the version 2 topics.

Each template states its inputs once, with a label. From these come the list-style wordings ("Given: ..."), the questions with a
missing input (one entry of the list is left out) and the worked program. The program is a second calculation in plain SI
floats, written separately from the pint formula in `solve`; the tests compare the two.
"""

from __future__ import annotations

import string
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from ..units import display_unit
from .base import Bound, Param, Template

# How a displayed value becomes SI in the worked programs. Written by hand, independent of pint.
TO_SI: dict[str, str] = {
    "dimensionless": "", "K": "", "kg": "", "m": "", "s": "", "m/s": "", "Pa": "", "N": "", "W": "", "J": "", "Hz": "", "1/K": "",
    "kg/m**3": "", "m**2": "", "m**3": "", "kg/s": "", "N/m": "", "N*m": "", "m**2/s": "", "Pa*s": "", "rad/s": "", "J/(kg*K)": "",
    "N*s/m": "", "kg/m": "", "m/s**2": "", "W/(m*K)": "", "W/m**2": "", "J/kg": "", "rad": "", "kg/(N*s)": "", "rad/m": "",
    "km": "1000", "cm": "0.01", "mm": "0.001", "ft": "0.3048", "inch": "0.0254", "nmi": "1852",
    "km/s": "1000", "kt": "1852 / 3600", "km/h": "1 / 3.6", "ft/s": "0.3048", "ft/min": "0.3048 / 60",
    "kPa": "1e3", "MPa": "1e6", "GPa": "1e9", "bar": "1e5", "psi": "6894.757", "ksi": "6.894757e6",
    "kN": "1e3", "MN": "1e6", "lbf": "4.448222", "lb": "0.45359237", "g": "0.001",
    "kW": "1e3", "MW": "1e6", "hp": "745.69987", "kJ/kg": "1e3", "MJ/kg": "1e6", "kW/m**2": "1e3",
    "min": "60", "h": "3600", "ft**2": "0.09290304", "cm**2": "1e-4", "mm**2": "1e-6", "cm**4": "1e-8", "mm**4": "1e-12",
    "kN/m": "1e3", "N/mm": "1e3", "kN*m": "1e3", "lb/s": "0.45359237", "rpm": "2 * pi / 60", "deg": "pi / 180", "deg/m": "pi / 180",
    "slug/ft**3": "515.3788", "km**3/s**2": "1e9", "mm/s": "0.001", "mg/(N*s)": "1e-6", "lb/(lbf*h)": "0.45359237 / (4.448222 * 3600)",
    "g/mol": "0.001",
}


@dataclass(frozen=True)
class Worked:
    plan: str  # formulas in words, as in the code prompt
    code: str  # uses the input names in SI and assigns the answer in SI to `ans`
    ask: str  # the task without its inputs
    labels: dict[str, str]
    omit: tuple[str, ...]  # inputs whose absence makes the question unsolvable


WORKED: dict[str, Worked] = {}
# Inputs a reader could replace by a usual value (air, sea level, ideal device): never left out on purpose.
ASSUMABLE = {"gamma", "e", "eta", "etab", "nu", "rho", "mu", "pa"}


def P(name: str, label: str, lo: Bound, hi: Bound, unit: str = "dimensionless", alt: Sequence[str] = (), sig: int = 3,
      log: bool = False, integer: bool = False) -> tuple[Param, str]:
    return Param(name, lo, hi, unit, tuple(alt), sig, log, integer), label


def _lists(ask: str, labels: dict[str, str]) -> tuple[str, ...]:
    return (f"{ask} Given: " + ", ".join(f"{label} = {{{n}}}" for n, label in labels.items()) + ".",
            "Data: " + "; ".join(f"{label} {{{n}}}" for n, label in labels.items()) + f". {ask}")


def make(id: str, family: str, difficulty: int, ask: str, params: Sequence[tuple[Param, str]], prose: Sequence[str], name: str,
         units: Sequence[str], solve: Callable[[SimpleNamespace], Any], plan: str, code: str,
         valid: Callable[[SimpleNamespace], bool] | None = None, keep: Sequence[str] = (), tags: tuple[str, ...] = ()) -> Template:
    """`keep`: inputs that are never left out, besides the usual ones."""
    labels = {p.name: label for p, label in params}
    assert id not in WORKED, id
    omit = tuple(n for n in labels if n not in ASSUMABLE and n not in keep) if len(labels) > 1 else ()
    WORKED[id] = Worked(plan, code.strip(), ask, labels, omit)
    return Template(id=id, family=family, difficulty=difficulty, params=tuple(p for p, _ in params),
                    phrasings=(*prose, *_lists(ask, labels)), answer_name=name, answer_units=tuple(units), solve=solve,
                    valid=valid, tags=tags)


def missing_input_question(t: Template, given: dict[str, dict[str, Any]], leave_out: str, style: int) -> str:
    """The list-style wording without one input."""
    w = WORKED[t.id]
    labels = {n: label for n, label in w.labels.items() if n != leave_out}
    return _lists(w.ask, labels)[style].format(**{k: g["text"] for k, g in given.items()})


def worked_solution(template_id: str, given: dict[str, dict[str, Any]], unit: str) -> str:
    """Plan and program for one item, in the format of the code prompt."""
    w = WORKED[template_id]
    lines = []
    for n, g in given.items():
        factor = TO_SI[g["unit"]]
        note = f"{w.labels[n]}, {display_unit(g['unit'])}{' to SI' if factor else ''}" if g["unit"] != "dimensionless" else w.labels[n]
        value = g["text"] if g["unit"] == "dimensionless" else string_number(g["text"])
        lines.append(f"{n} = {value}{' * ' + factor if factor else ''}  # {note}")
    back = TO_SI[unit]
    back = f" / ({back})" if " " in back else f" / {back}" if back else ""
    shown = display_unit(unit)
    out = f'print(f"ANSWER: {{ans{back}:.6g}}{" " + shown if shown else ""}")'
    return "\n".join([f"Plan: {w.plan}", "```python", *lines, w.code, out, "```"])


def string_number(text: str) -> str:
    """The number at the start of a displayed quantity ("35.2 kPa" or "12°")."""
    return text.split(" ")[0].rstrip("°")


def refusal(what: str, label: str) -> str:
    return (f"Plan: the {what} depends on the {label}. The question does not give it, and it does not follow from the other values, "
            'so the problem cannot be solved as stated.\n```python\nprint("ANSWER: not enough information")\n```')


def fields(text: str) -> set[str]:
    return {f for _, f, _, _ in string.Formatter().parse(text) if f}
