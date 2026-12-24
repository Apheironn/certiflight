"""Reward for GRPO, built on the verifier.

1.0 for a correct answer, 0.0 for a readable but wrong one, and a small penalty when there is no answer line the
verifier can read. A missing unit costs a little, so dropping the unit is never the better choice. The penalties
are far smaller than the gain from a correct answer: they break ties in groups where every attempt is wrong.
In code mode the program is run first and its output is graded; no program, a crash or a time-out leaves no answer
line and so counts as unreadable. Giving up on a solvable question costs as much; on a question that lacks an input
"not enough information" is the correct answer and any number earns nothing.
"""

from __future__ import annotations

from typing import Any

from .prompts import CODE_MODES
from .sandbox import extract_code, run_code, strip_thinking
from .verify import VerifyResult, check

CORRECT = 1.0
UNREADABLE_PENALTY = -0.2
MISSING_UNIT_PENALTY = -0.1
EXEC_TIMEOUT = 5.0  # seconds; a correct program needs about 0.3
UNREADABLE = ("no_answer", "placeholder", "bad_number", "bad_unit", "refused")  # refused: a solvable question was given up


def score(response: str, item: dict[str, Any], mode: str = "cot") -> tuple[float, VerifyResult]:
    """Reward and verifier result for one response, graded on the same text as in `certiflight.eval`."""
    text = strip_thinking(response)
    if mode in CODE_MODES:
        code = extract_code(response)
        text = run_code(code, EXEC_TIMEOUT, mode=mode).stdout if code is not None else ""
    result = check(text, item)
    reward = CORRECT if result.correct else 0.0
    if result.reason in UNREADABLE:
        reward += UNREADABLE_PENALTY
    elif result.unit_missing:
        reward += MISSING_UNIT_PENALTY
    return reward, result
