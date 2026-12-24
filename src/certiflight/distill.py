"""Turn teacher runs into a distillation (SFT) dataset, keeping only verified solutions.

Stage A (teacher without thinking, several samples per training question):
    python -m certiflight.eval --model Qwen/Qwen3-8B-FP8 --mode cot --split train --limit 6000 \\
        --n 4 --temperature 0.7 --top-p 0.8 --extra-body '{"top_k": 20}' --no-think --tag teacherA

List the questions stage A could not solve, as an items file for stage B:
    python -m certiflight.distill hard runs/*teacherA --out data/v0/train_hard.jsonl

Stage B (teacher thinking, hard questions only), then build the dataset from both stages:
    python -m certiflight.distill build runs/*teacherA runs/*teacherB --out data/distill/v1

The dataset is in chat format (system + user + assistant) with the frozen CoT system prompt, so the student
is trained on exactly the prompt it is evaluated with. Thinking blocks are removed and each solution ends at
its ANSWER line.

Code mode (version 2): `certiflight.translate` turns the text solutions into programs, then
    python -m certiflight.distill build runs/*translated --mode code_si --data data/v0 data/v1 data/real --out data/distill/code-v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .prompts import SYSTEMS
from .sandbox import strip_thinking

FORBIDDEN_SPLITS = ("val", "test_id", "test_ood", "val_comp", "test_comp_new", "test_comp_deep", "gate",
                    "val_new", "val_hard", "val_missing", "test_new", "test_new_chain", "test_missing")
MAX_PROGRAM_ERROR = 0.005  # a program does not round on the way, so a larger error is a wrong constant or a coarse print
_ANSWER_LINE = re.compile(r"^[ \t>*_#-]*ANSWER[ \t*_]*[:=].*$", re.IGNORECASE | re.MULTILINE)


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def _qhash(question: str) -> str:
    return hashlib.sha1(_norm(question).encode()).hexdigest()


def load_run(run_dir: Path, mode: str = "cot") -> tuple[dict[str, Any], list[dict[str, Any]]]:
    cfg = json.loads((run_dir / "config.json").read_text())
    if cfg["split"] in FORBIDDEN_SPLITS:
        raise SystemExit(f"{run_dir}: split {cfg['split']!r} is an evaluation split; never distil from it")
    if cfg["mode"] != mode:
        raise SystemExit(f"{run_dir}: mode {cfg['mode']!r}, expected {mode!r}")
    path = run_dir / "results.jsonl"
    if not path.exists() and (run_dir / "results.partial.jsonl").exists():
        # A run that is still going, or was stopped: use the items finished so far.
        path = run_dir / "results.partial.jsonl"
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:  # the last line of a write that was cut off
            continue
    if path.name == "results.partial.jsonl":
        print(f"{run_dir}: unfinished run, using its {len(records)} finished items", file=sys.stderr)
    return cfg, records


def clean_solution(text: str) -> str | None:
    """Drop the thinking block and anything after the last ANSWER line."""
    body = strip_thinking(text).strip()
    matches = list(_ANSWER_LINE.finditer(body))
    if not matches:
        return None
    return body[: matches[-1].end()].strip()


def clean_program(text: str) -> str | None:
    """The plan and its one code block, without anything after the block."""
    body = strip_thinking(text).strip()
    if body.count("```") != 2 or body.count("```python") != 1:
        return None
    return body[: body.rindex("```") + 3]


def usable(sample: dict[str, Any]) -> bool:
    v = sample["verify"]
    return bool(
        v["correct"] and v.get("unit_as_requested") and not v.get("unit_missing") and sample["finish_reason"] == "stop"
    )


def usable_program(sample: dict[str, Any]) -> bool:
    """Right, precise, and computed from the inputs (checked by `certiflight.translate`)."""
    return (usable(sample) and (sample["verify"].get("rel_error") or 0.0) <= MAX_PROGRAM_ERROR
            and sample.get("unused_inputs") == [])


def evaluation_question_hashes(*data_dirs: Path) -> set[str]:
    hashes: set[str] = set()
    for path in [d / f"{split}.jsonl" for d in data_dirs for split in FORBIDDEN_SPLITS]:
        if path.exists():
            lines = path.read_text(encoding="utf-8").splitlines()
            hashes |= {_qhash(json.loads(line)["question"]) for line in lines if line.strip()}
    return hashes


def build(
    run_dirs: list[Path],
    data_dir: Path | list[Path],
    out: Path,
    per_question: int = 2,
    val_frac: float = 0.03,
    seed: int = 0,
    max_chars: int = 6000,
    mode: str = "cot",
) -> dict[str, Any]:
    eval_hashes = evaluation_question_hashes(*([data_dir] if isinstance(data_dir, Path) else data_dir))
    accept, clean = (usable, clean_solution) if mode == "cot" else (usable_program, clean_program)
    by_id: dict[str, dict[str, Any]] = {}
    candidates: dict[str, dict[str, str]] = defaultdict(dict)  # id -> normalized text -> (text, source)
    sources: dict[str, dict[str, str]] = defaultdict(dict)
    seen_questions: set[str] = set()

    for run_dir in run_dirs:
        cfg, records = load_run(run_dir, mode)
        source = cfg.get("tag") or run_dir.name
        for r in records:
            if _qhash(r["question"]) in eval_hashes:
                raise SystemExit(f"{run_dir}: question {r['id']} also appears in an evaluation split")
            seen_questions.add(r["id"])
            by_id[r["id"]] = r
            for s in r["samples"]:
                if not accept(s):
                    continue
                sol = clean(s["text"])
                if sol is None or len(sol) > max_chars:
                    continue
                key = _norm(sol)
                if key not in candidates[r["id"]]:
                    candidates[r["id"]][key] = sol
                    sources[r["id"]][key] = source

    rng = random.Random(seed)
    rows: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    for qid in sorted(candidates):
        r = by_id[qid]
        keys = sorted(candidates[qid])
        rng.shuffle(keys)
        split = "val" if int(_qhash(r["question"])[:8], 16) / 0xFFFFFFFF < val_frac else "train"
        for key in keys[:per_question]:
            rows[split].append(
                {
                    "id": qid,
                    "template": r["template"],
                    "family": r["family"],
                    "difficulty": r["difficulty"],
                    "unit_mode": r["unit_mode"],
                    "source": sources[qid][key],
                    "messages": [
                        {"role": "system", "content": SYSTEMS[mode]},
                        {"role": "user", "content": r["question"]},
                        {"role": "assistant", "content": candidates[qid][key]},
                    ],
                }
            )
    rng.shuffle(rows["train"])

    out.mkdir(parents=True, exist_ok=True)
    for split, items in rows.items():
        with (out / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")

    per_template_seen = Counter(by_id[q]["template"] for q in seen_questions)
    per_template_solved = Counter(by_id[q]["template"] for q in candidates)
    all_rows = rows["train"] + rows["val"]
    stats = {
        "runs": [str(d) for d in run_dirs],
        "questions_seen": len(seen_questions),
        "questions_with_verified_solution": len(candidates),
        "coverage": len(candidates) / max(1, len(seen_questions)),
        "examples": {k: len(v) for k, v in rows.items()},
        "by_source": dict(Counter(r["source"] for r in all_rows)),
        "mean_solution_chars": sum(len(r["messages"][2]["content"]) for r in all_rows) / max(1, len(all_rows)),
        "coverage_by_template": {
            t: {"seen": per_template_seen[t], "solved": per_template_solved[t],
                "coverage": per_template_solved[t] / per_template_seen[t]}
            for t in sorted(per_template_seen)
        },
        "settings": {"per_question": per_question, "val_frac": val_frac, "seed": seed, "max_chars": max_chars,
                     "mode": mode},
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


def hard(run_dirs: list[Path], data_dir: Path, out: Path, source_split: str = "train") -> int:
    """Write the items no teacher sample solved, in the generator's item format, for a stage-B run."""
    solved: set[str] = set()
    attempted: set[str] = set()
    for run_dir in run_dirs:
        _, records = load_run(run_dir)
        for r in records:
            attempted.add(r["id"])
            if any(usable(s) for s in r["samples"]):
                solved.add(r["id"])
    missing = attempted - solved
    items = [json.loads(line) for line in (data_dir / f"{source_split}.jsonl").read_text().splitlines() if line.strip()]
    selected = [it for it in items if it["id"] in missing]
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for it in selected:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    return len(selected)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build the SFT dataset from teacher runs")
    b.add_argument("runs", nargs="+", type=Path)
    b.add_argument("--data", nargs="+", type=Path, default=[Path("data/v0")], help="folders whose test questions are blocked")
    b.add_argument("--mode", choices=("cot", "code_si"), default="cot")
    b.add_argument("--out", type=Path, default=Path("data/distill/v1"))
    b.add_argument("--per-question", type=int, default=2, help="max distinct verified solutions per question")
    b.add_argument("--val-frac", type=float, default=0.03)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--max-chars", type=int, default=6000)
    h = sub.add_parser("hard", help="list questions no teacher sample solved (input for stage B)")
    h.add_argument("runs", nargs="+", type=Path)
    h.add_argument("--data", type=Path, default=Path("data/v0"))
    h.add_argument("--out", type=Path, default=Path("data/v0/train_hard.jsonl"))
    args = ap.parse_args(argv)

    if args.cmd == "build":
        s = build(args.runs, args.data, args.out, args.per_question, args.val_frac, args.seed, args.max_chars,
                  args.mode)
        print(f"questions {s['questions_seen']}, with a verified solution {s['questions_with_verified_solution']} "
              f"({100 * s['coverage']:.1f} %), examples {s['examples']} -> {args.out}", file=sys.stderr)
        print("coverage by template (lowest first):", file=sys.stderr)
        for t, c in sorted(s["coverage_by_template"].items(), key=lambda kv: kv[1]["coverage"]):
            print(f"  {100 * c['coverage']:5.1f} %  {c['solved']:5d}/{c['seen']:<5d} {t}", file=sys.stderr)
    else:
        n = hard(args.runs, args.data, args.out)
        print(f"{n} unsolved questions -> {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
