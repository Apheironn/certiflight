"""Accuracy with bootstrap confidence intervals, pass@k, and grouped breakdowns."""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from typing import Any


def bootstrap_ci(values: list[float], n_boot: int = 1000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean, resampling items."""
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = means[int(alpha / 2 * n_boot)]
    hi = means[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return (lo, hi)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator (Chen et al., 2021): 1 - C(n-c, k) / C(n, k)."""
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def summarize(values: list[float]) -> dict[str, Any]:
    lo, hi = bootstrap_ci(values)
    return {"n": len(values), "acc": sum(values) / len(values) if values else float("nan"), "ci95": [lo, hi]}


def grouped(records: Iterable[dict], key: Callable[[dict], Any], value: Callable[[dict], float]) -> dict[str, Any]:
    groups: dict[str, list[float]] = defaultdict(list)
    for r in records:
        groups[str(key(r))].append(value(r))
    return {k: summarize(v) for k, v in sorted(groups.items())}


def ood_kind(r: dict) -> str:
    return r["tags"][0] if r.get("tags") else "in_distribution"


def compute_summary(records: list[dict]) -> dict[str, Any]:
    """records: one per item, each with `samples` (list of graded samples)."""
    n_samples = len(records[0]["samples"]) if records else 0

    def first(r):
        return float(r["samples"][0]["verify"]["correct"])

    out: dict[str, Any] = {
        "n_items": len(records),
        "samples_per_item": n_samples,
        "acc_first_sample": summarize([first(r) for r in records]),
        "by_family": grouped(records, lambda r: r["family"], first),
        "by_difficulty": grouped(records, lambda r: r["difficulty"], first),
        "by_unit_mode": grouped(records, lambda r: r["unit_mode"], first),
        "by_ood_kind": grouped(records, ood_kind, first),
        "by_template": grouped(records, lambda r: r["template"], first),
    }
    if n_samples > 1:
        counts = [sum(s["verify"]["correct"] for s in r["samples"]) for r in records]
        out["mean_acc_all_samples"] = summarize([c / n_samples for c in counts])
        out["pass_at_k"] = {
            str(k): sum(pass_at_k(n_samples, c, k) for c in counts) / len(counts)
            for k in sorted({1, min(4, n_samples), n_samples})
        }

    reasons = Counter(s["verify"]["reason"] for r in records for s in r["samples"])
    total = sum(reasons.values())
    out["failure_reasons"] = {k: v / total for k, v in reasons.most_common()}
    correct = [s for r in records for s in r["samples"] if s["verify"]["correct"]]
    out["correct_but_other_unit"] = (
        sum(not s["verify"]["unit_as_requested"] for s in correct) / len(correct) if correct else 0.0
    )
    pot = [s for r in records for s in r["samples"] if "exec" in s]
    if pot:
        out["pot"] = {
            "no_code_block": sum(s["exec"] is None for s in pot) / len(pot),
            "runtime_error": sum(bool(s["exec"]) and s["exec"]["returncode"] not in (0, None) for s in pot) / len(pot),
            "timeout": sum(bool(s["exec"]) and s["exec"]["timed_out"] for s in pot) / len(pot),
        }
    return out
