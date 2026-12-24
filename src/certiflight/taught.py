"""Training examples for the new topics of version 2: worked programs, refusals, and a share of the older code data.

    python -m certiflight.taught --data data/v2 --keep data/distill/code-v1 --out data/distill/v5

A model cannot find a formula by practice that it has never seen (version 2, stage 3: some types gave no right sample
in thousands). The new topics therefore start with worked solutions written with the templates. Every program is run in the
sandbox and graded by the verifier before it is used. The older examples are repeated so that the model keeps those skills.

Only the first --new questions of train_new are used here; GRPO practises on the rest (train_grpo --skip).
Writes train.jsonl, val.jsonl (for the loss, not an evaluation set) and stats.json in the format of `distill build`.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .distill import FORBIDDEN_SPLITS, evaluation_question_hashes
from .eval import grade_sample
from .generate import _qhash
from .prompts import SYSTEMS
from .templates.syllabus import NEW_ALL
from .templates.worked import refusal, worked_solution
from .train_sft import read_jsonl

MODE = "code_si"


def solution(item: dict[str, Any]) -> str:
    if item["answer"].get("unsolvable"):
        t = NEW_ALL.get(item["template"])
        return refusal(t.answer_name if t else "answer", item["missing"]["label"])
    return worked_solution(item["template"], item["given"], item["answer"]["unit"])


def example(item: dict[str, Any], source: str) -> dict[str, Any]:
    return {**{k: item[k] for k in ("id", "template", "family", "difficulty", "unit_mode")}, "source": source,
            "messages": [{"role": "system", "content": SYSTEMS[MODE]}, {"role": "user", "content": item["question"]},
                         {"role": "assistant", "content": solution(item)}]}


def check_all(items: list[dict[str, Any]], workers: int = 8) -> None:
    """Stop if any example is wrong when it is run and graded exactly like a model's answer."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda i: grade_sample(solution(i), "stop", i, MODE, 10.0)["verify"], items))
    bad = [(i["id"], i["template"], r) for i, r in zip(items, results, strict=True) if not r["correct"]]
    if bad:
        raise SystemExit(f"{len(bad)} worked examples are wrong, first: {bad[:3]}")


def build(data: Path, keep: Path, out: Path, new: int, missing: int, old: int, seed: int = 0, val_share: float = 0.03) -> dict[str, Any]:
    items = read_jsonl(data / "train_new.jsonl", new) + read_jsonl(data / "train_missing.jsonl", missing)
    blocked = evaluation_question_hashes(*(p for p in data.parent.iterdir() if p.is_dir()))
    if any(i["split"] in FORBIDDEN_SPLITS or _qhash(i["question"]) in blocked for i in items):
        raise SystemExit("an evaluation question is among the training items")
    check_all(items)
    rng = random.Random(seed)
    rows = [example(i, "refusal" if i["answer"].get("unsolvable") else "worked") for i in items]
    before = read_jsonl(keep / "train.jsonl")
    rows += rng.sample(before, min(old, len(before)))
    rng.shuffle(rows)
    n_val = round(val_share * len(rows))
    out.mkdir(parents=True, exist_ok=True)
    for name, part in (("val", rows[:n_val]), ("train", rows[n_val:])):
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in part)
    kinds = Counter("refusal" if r["source"] == "refusal" else "worked" if r["source"] == "worked" else "older code data" for r in rows)
    stats = {"examples": {"train": len(rows) - n_val, "val": n_val}, "kinds": dict(kinds),
             "types_taught": len({i["template"] for i in items if not i["answer"].get("unsolvable")}),
             "settings": {"new": new, "missing": missing, "old": old, "seed": seed}}
    (out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/v2"))
    ap.add_argument("--keep", type=Path, default=Path("data/distill/code-v1"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--new", type=int, default=4000)
    ap.add_argument("--missing", type=int, default=500)
    ap.add_argument("--old", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    print(json.dumps(build(args.data, args.keep, args.out, args.new, args.missing, args.old, args.seed), indent=2))


if __name__ == "__main__":
    main()
