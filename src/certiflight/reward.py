"""Reward for GRPO, built on the verifier.

1.0 for a correct answer, 0.0 for a readable but wrong one, and a small penalty when there is no answer line the
verifier can read. A missing unit costs a little, so dropping the unit is never the better choice. The penalties
are far smaller than the gain from a correct answer: they break ties in groups where every attempt is wrong.
"""

from __future__ import annotations

from typing import Any

from .sandbox import strip_thinking
from .verify import VerifyResult, check

CORRECT = 1.0
UNREADABLE_PENALTY = -0.2
MISSING_UNIT_PENALTY = -0.1
UNREADABLE = ("no_answer", "placeholder", "bad_number", "bad_unit")


def score(response: str, item: dict[str, Any]) -> tuple[float, VerifyResult]:
    """Reward and verifier result for one response, graded on the same text as in `certiflight.eval`."""
    result = check(strip_thinking(response), item)
    reward = CORRECT if result.correct else 0.0
    if result.reason in UNREADABLE:
        reward += UNREADABLE_PENALTY
    elif result.unit_missing:
        reward += MISSING_UNIT_PENALTY
    return reward, result
