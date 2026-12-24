"""Prompts for the two answer modes. The same prompts are used for evaluation and training.

"cot" and "pot" are FROZEN since stage 1 (prompt version p2). Do not edit: every later comparison depends on these exact strings.
A stage 1 experiment (p3) added pint usage notes to the PoT prompt; it halved PoT accuracy and was reverted.
"""

from __future__ import annotations

from typing import Any

REFERENCE = """Reference data (use these values):
- Standard gravity g0 = 9.80665 m/s^2
- Air: R = 287.05287 J/(kg K), gamma = 1.4
- ISA: T0 = 288.15 K, p0 = 101325 Pa, temperature lapse rate 0.0065 K/m up to 11000 m geopotential altitude; isothermal at 216.65 K from 11000 m to 20000 m."""

SYSTEM_COT = f"""You are an aerospace engineer. Solve the problem step by step. Keep track of units and convert them carefully.

{REFERENCE}

End your response with exactly one final line that starts with "ANSWER:", followed by your numerical result and the unit the question asks for. Plain text only: no LaTeX, no brackets. Examples:
ANSWER: 12.4 kN
ANSWER: 3.07e-4 slug/ft^3
For a dimensionless result write only the number, for example:
ANSWER: 0.512"""

SYSTEM_POT = f"""You are an aerospace engineer who solves problems by writing Python.
Write one Python program, in a single ```python code block, that computes the answer.
The program may use the math module and the pint library (for example: import pint; ureg = pint.UnitRegistry()).

{REFERENCE}

The program must end by printing exactly one line that starts with "ANSWER:", followed by the numerical result and the unit the question asks for, for example:
print(f"ANSWER: {{range_km:.4g}} km")
For a dimensionless result print only the number, for example:
print(f"ANSWER: {{cl:.4g}}")"""

# Code mode (version 2 of the project), prompt version p4: FROZEN, chosen on val and val_comp (docs/PLAN_V2.md).
SYSTEM_CODE_SI = f"""You are an aerospace engineer who solves problems by writing Python.
First write a short plan: what is given, which formulas follow each other, and the unit of the answer. Then write one Python program, in a single ```python code block, that computes the answer. Convert every input to SI units first, compute with plain numbers, and convert the result to the unit the question asks for at the end.

{REFERENCE}

The program already defines g0, R, gamma, T0 and p0 with the values above and all functions of the math module (sqrt, log, exp, tan, pi, ...). It must end by printing exactly one line that starts with "ANSWER:", followed by the result and its unit. For a dimensionless result print only the number.

Example. Question: A 1200 lb trolley moves at 90 kt. What braking force stops it within 400 ft? Give the force in kN.
Plan: kinetic energy equals braking force times distance, so F = m V^2 / (2 s).
```python
m = 1200 * 0.45359237  # kg
V = 90 * 1852 / 3600  # m/s
s = 400 * 0.3048  # m
F = m * V**2 / (2 * s)  # N
print(f"ANSWER: {{F / 1000:.6g}} kN")
```"""

SYSTEMS = {"cot": SYSTEM_COT, "pot": SYSTEM_POT, "code_si": SYSTEM_CODE_SI}
CODE_MODES = ("pot", "code_si")


def build_messages(item: dict[str, Any], mode: str, use_system: bool = True) -> list[dict[str, str]]:
    system = SYSTEMS[mode]
    if use_system:
        return [{"role": "system", "content": system}, {"role": "user", "content": item["question"]}]
    return [{"role": "user", "content": f"{system}\n\nProblem: {item['question']}"}]
