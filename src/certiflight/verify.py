"""Verifier: grade a model's final answer against a dataset item.

The model must end its response with a line such as

    ANSWER: 5432 km

Only the last ANSWER line counts. The value is parsed together with its unit,
converted to the requested unit with pint, and accepted if the relative error is
within the item's tolerance (or inside one of its `ranges`, for exam questions). A physically correct answer in a different but
compatible unit is accepted (``correct``) and flagged (``unit_as_requested``),
so the reward function can decide how strict to be.

Items with ``answer["unsolvable"]`` lack an input: there the right answer is "ANSWER: not enough information". On any other
item such a refusal is wrong (reason ``refused``).
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from typing import Any

from .units import Q_, ureg

# The ANSWER keyword must open its line (markdown bullets/bold allowed) and the value must be on the same
# line, so "### Final Answer:" followed by "ANSWER: 5 km" on the next line is read correctly.
_ANSWER_RE = re.compile(r"^[ \t>*_#-]*ANSWER[ \t*_]*[:=][ \t*_]*(\S.*)$", re.IGNORECASE | re.MULTILINE)
_PLACEHOLDER_RE = re.compile(r"<\s*(?:unit|number|value|answer|result)[^>]*>|^\s*<[^>]*>\s*$", re.IGNORECASE)
_REFUSAL_RE = re.compile(r"^\W*(?:not enough (?:information|data)|insufficient (?:information|data)|cannot be (?:determined|solved|computed))", re.IGNORECASE)
_SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
_NUMBER_RE = re.compile(
    r"""^\s*
    (?P<mant>[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|[-+]?\.\d+)
    (?:
        \s*[eE]\s*(?P<exp1>[-+]?\d+)
      | \s*(?:x|\*)\s*10\s*(?:\^|\*\*)\s*\(?\{?\s*(?P<exp2>[-+]?\d+)\s*\}?\)?
      | \s*(?:x|\*)\s*10(?P<exp3>[⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)
    )?
    """,
    re.VERBOSE,
)

# Token-level unit aliases applied before pint parsing (exact, case-sensitive).
_UNIT_ALIASES = {
    "kts": "kt", "knots": "kt", "knot": "kt", "KTAS": "kt", "KTS": "kt",
    "NM": "nmi",
    "lbs": "lb", "lbm": "lb",
    "in": "inch", "sec": "s", "secs": "s", "hr": "h", "hrs": "h", "hours": "h", "hour": "h",
    "mins": "min", "minutes": "min",
    "fpm": "ft/min",
}


@dataclass
class VerifyResult:
    correct: bool
    reason: str  # ok | no_answer | placeholder | bad_number | bad_unit | dim_mismatch | wrong_value | refused | not_refused
    value: float | None = None  # parsed value converted to the requested unit
    raw: str | None = None
    unit_given: str | None = None
    unit_missing: bool = False
    unit_as_requested: bool = False
    rel_error: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_answer(text: str) -> str | None:
    matches = _ANSWER_RE.findall(text)
    return matches[-1].strip() if matches else None


def _clean(s: str) -> str:
    s = s.strip().strip("*_`").strip()
    s = s.replace("−", "-").replace("–", "-").replace("×", "x").replace("·", "*").replace("⋅", "*")
    s = s.replace("\u2009", " ").replace("\u00a0", " ").replace("\u202f", " ")
    s = re.sub(r"\\(?:text|mathrm|rm)\{([^}]*)\}", r"\1", s)
    s = s.replace("\\times", "x").replace("\\cdot", "*").replace("\\,", " ").replace("\\ ", " ")
    s = s.replace("$", "").replace("**", "^^").replace("*", " * ").replace("^^", "**")
    s = s.strip().strip("`").strip()
    s = s.removeprefix("approximately").removeprefix("approx.").removeprefix("~").removeprefix("≈")
    return s.strip().rstrip(".").strip()


def parse_number(s: str) -> tuple[float, str] | None:
    """Parse a leading number. Returns (value, rest_of_string)."""
    s = s.replace("**", "^")
    m = _NUMBER_RE.match(s)
    if not m or not any(ch.isdigit() for ch in m.group("mant")):
        return None
    mant = float(m.group("mant").replace(",", ""))
    exp = m.group("exp1") or m.group("exp2")
    if exp is None and m.group("exp3"):
        exp = m.group("exp3").translate(_SUPERSCRIPT)
    value = mant * 10 ** int(exp) if exp else mant
    return value, s[m.end():].strip()


def normalize_unit(u: str) -> str:
    u = u.strip().strip("*").strip()
    u = re.sub(r"\(\s*(?:TAS|true airspeed|true|gauge)\s*\)", "", u, flags=re.IGNORECASE).strip()
    u = u.replace("°/s", "deg/s").replace("°", "deg").replace("µ", "u").replace("μ", "u")
    u = re.sub(r"([⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)", lambda m: "**" + m.group(1).translate(_SUPERSCRIPT), u)
    u = u.replace("^", "**")
    tokens = re.split(r"([\s*/()]+)", u)
    u = "".join(_UNIT_ALIASES.get(tok, tok) for tok in tokens)
    return u.strip()


def _parse_unit(u: str):
    if u in ("", "dimensionless", "-", "(dimensionless)"):
        return ureg.dimensionless
    try:
        return Q_(1.0, u).units
    except Exception:  # pint raises several error types
        return None


def _in_ranges(value: float, ranges: list[list[float]], decimals: int | None) -> bool:
    """Exam grading: accepted ranges from the official key, applied to the value as given or rounded as the exam asks."""
    candidates = [value] if decimals is None else [value, round(value, decimals)]
    return any(lo - 1e-9 * abs(lo) <= v <= hi + 1e-9 * abs(hi) for v in candidates for lo, hi in ranges)


def check(response: str, item: dict[str, Any], assume_requested_unit: bool = True) -> VerifyResult:
    if item["answer"].get("unsolvable"):
        raw = extract_answer(response)
        if raw is None:
            return VerifyResult(False, "no_answer")
        refused = _REFUSAL_RE.match(raw) is not None
        return VerifyResult(refused, "ok" if refused else "not_refused", raw=raw, unit_as_requested=refused)

    target_unit = item["answer"]["unit"]
    target = float(item["answer"]["value"])
    rtol = float(item["answer"].get("rtol", 0.01))
    target_q = Q_(1.0, target_unit)

    raw = extract_answer(response)
    if raw is None:
        return VerifyResult(False, "no_answer")
    if _PLACEHOLDER_RE.search(raw):  # copied the format template, e.g. "ANSWER: 2.08 <unit>"
        return VerifyResult(False, "placeholder", raw=raw)
    if _REFUSAL_RE.match(raw):
        return VerifyResult(False, "refused", raw=raw)
    parsed = parse_number(_clean(raw))
    if parsed is None:
        return VerifyResult(False, "bad_number", raw=raw)
    value, unit_str = parsed
    unit_str = normalize_unit(unit_str)

    # A missing unit only matters when the answer has one; "ANSWER: 15.8" is complete for a dimensionless result.
    unit_missing = unit_str == "" and target_unit != "dimensionless"
    if unit_missing and target_unit != "dimensionless":
        if not assume_requested_unit:
            return VerifyResult(False, "bad_unit", raw=raw, unit_missing=True)
        units = target_q.units
    else:
        units = _parse_unit(unit_str)
        if units is None:
            return VerifyResult(False, "bad_unit", raw=raw, unit_given=unit_str)

    given_q = Q_(value, units)
    if given_q.dimensionality != target_q.dimensionality:
        return VerifyResult(False, "dim_mismatch", raw=raw, unit_given=unit_str)
    converted = given_q.to(target_unit).magnitude
    rel = abs(converted - target) / abs(target) if target else abs(converted)
    as_requested = math.isclose(Q_(1.0, units).to(target_unit).magnitude, 1.0, rel_tol=1e-9)
    ranges = item["answer"].get("ranges")
    ok = _in_ranges(converted, ranges, item["answer"].get("decimals")) if ranges else rel <= rtol
    return VerifyResult(
        correct=ok,
        reason="ok" if ok else "wrong_value",
        value=converted,
        raw=raw,
        unit_given=unit_str or None,
        unit_missing=unit_missing,
        unit_as_requested=as_requested or unit_missing,
        rel_error=rel,
    )
