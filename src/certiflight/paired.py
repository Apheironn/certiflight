"""Compare runs on the same questions: accuracy per run, and paired differences against the first run.

    python -m certiflight.paired runs/BASE_RUN runs/OTHER_RUN ... [--by tags]

A question's score is the share of its samples that are correct, so runs with 8 samples give less noisy scores than
greedy ones. The intervals are 95 % bootstrap intervals over questions; the p-value is a two-sided sign-flip
permutation test on the per-question differences.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


def question_scores(run_dir: Path) -> tuple[dict[str, float], dict[str, dict[str, Any]]]:
    scores, items = {}, {}
    for line in (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        ok = [s["verify"]["correct"] for s in r["samples"]]
        scores[r["id"]] = sum(ok) / len(ok) if ok else 0.0
        items[r["id"]] = r
    return scores, items


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def bootstrap_ci(xs: list[float], n: int = 5000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    means = sorted(mean(rng.choices(xs, k=len(xs))) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def sign_flip_p(diffs: list[float], n: int = 10_000, seed: int = 0) -> float:
    rng = random.Random(seed)
    moved = [d for d in diffs if d]
    observed = abs(sum(moved)) - 1e-12
    hits = sum(abs(sum(d if rng.random() < 0.5 else -d for d in moved)) >= observed for _ in range(n))
    return (hits + 1) / (n + 1)


def compare(base: dict[str, float], other: dict[str, float]) -> dict[str, float]:
    if base.keys() != other.keys():
        raise SystemExit(f"the runs hold different questions ({len(base.keys() ^ other.keys())} not in both)")
    diffs = [other[k] - base[k] for k in sorted(base)]
    lo, hi = bootstrap_ci(diffs)
    return {"diff": mean(diffs), "lo": lo, "hi": hi, "p": sign_flip_p(diffs)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--by", help="also show accuracy per value of this item field (family, template, tags)")
    args = ap.parse_args(argv)
    base: dict[str, float] = {}
    print("| run | n | accuracy % (95 % CI) | difference to the first (95 % CI) | p |\n|---|---|---|---|---|")
    groups: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for run in args.runs:
        scores, items = question_scores(run)
        lo, hi = bootstrap_ci(list(scores.values()))
        row = f"| {run.name} | {len(scores)} | {100 * mean(list(scores.values())):.1f} ({100 * lo:.1f} to {100 * hi:.1f}) |"
        if base:
            c = compare(base, scores)
            row += f" {100 * c['diff']:+.1f} ({100 * c['lo']:+.1f} to {100 * c['hi']:+.1f}) | {c['p']:.3f} |"
        else:
            base, row = scores, row + " | |"
        print(row)
        if args.by:
            for k, it in items.items():
                value = it.get(args.by)
                for v in value if isinstance(value, list) else [value]:
                    groups[run.name][str(v)].append(scores[k])
    for name, g in groups.items():
        print(f"\n{name}: " + ", ".join(f"{v} {100 * mean(xs):.1f} (n={len(xs)})" for v, xs in sorted(g.items())))


if __name__ == "__main__":
    main()
