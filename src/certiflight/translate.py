"""Turn verified text solutions into programs: training data for code mode (version 2, stage V3b).

    python -m certiflight.translate runs/*TEXT_RUN ... --model Qwen3-8B-FP8 --out runs/NAME

Reads text (CoT) runs on training questions. For each question the verified solution closest to the reference is shown
to the model behind --base-url, which writes a program with the frozen code prompt (p4). The result is a run
folder for `certiflight.distill build --mode code_si`; the stored question is the original one, without the solution.

A program that only copies numbers from the solution would teach nothing, so every right program is also run with
changed inputs: `samples[i]["unused_inputs"]` lists the numbers of the question that have no effect on its output.
A stopped run continues when the same command is given again.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import tokenize
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .distill import clean_solution, load_run, usable
from .eval import CompleteFn, evaluate, make_openai_client
from .sandbox import extract_code, run_code

MODE = "code_si"
MAX_CHARS = 6000  # longer text solutions are skipped, as in the text data set
REQUEST = """

A colleague has already solved this problem by hand. The solution is correct, apart from small rounding errors:

<<<
{solution}
>>>

Write your own short plan and program for the problem. Use the same formulas, but let the program compute every \
intermediate value from the numbers in the problem: do not copy intermediate results from the solution. Do not mention \
the colleague or the solution."""

_NUMBER = re.compile(r"(?<![\w.^])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?(?:e-?\d+)?)(?!\w*\^)")
_NOT_AN_INPUT = re.compile(r"CD = .*?AR\)|CL\^2|T\^1\.5|\b1-g|\b1 g\b")
_FACTORS = (1.07, 0.5)  # two sizes: a small change can vanish in rounding or stay inside the isothermal layer


def question_numbers(question: str) -> list[float]:
    text = _NOT_AN_INPUT.sub(" ", question)
    return sorted({float(x.replace(",", "")) for x in _NUMBER.findall(text)})


def _change(code: str, number: float, factor: float) -> str | None:
    """`code` with every literal equal to `number` scaled. If there is none, literals that carry a unit prefix or a
    percentage are taken instead (148 GPa as 148e9, 15 mm as 0.015), but not other powers of ten: 0.5 is not 5."""
    values = []
    for t in tokenize.generate_tokens(io.StringIO(code).readline):
        if t.type == tokenize.NUMBER:
            try:
                values.append((t, float(t.string.replace("_", ""))))
            except ValueError:  # hexadecimal or complex
                continue
    for exponents in ((0,), (-9, -6, -3, -2, 3, 6, 9)):
        hits = [(t, v) for t, v in values if v and any(abs(v - number * 10.0**e) <= 1e-9 * abs(v) for e in exponents)]
        if hits:
            lines = code.splitlines(keepends=True)
            for t, v in reversed(hits):
                row, start, end = t.start[0] - 1, t.start[1], t.end[1]
                lines[row] = lines[row][:start] + repr(v * factor) + lines[row][end:]
            return "".join(lines)
    return None


_RUN_ALL = """
import contextlib as _c, io as _i, json as _j
_base, _out = dict(globals()), []
for _src in _j.loads({variants!r}):
    _buf = _i.StringIO()
    try:
        with _c.redirect_stdout(_buf):
            exec(_src, dict(_base))
        _out.append(_buf.getvalue())
    except Exception as _e:
        _out.append("error " + type(_e).__name__)
print(_j.dumps(_out))
"""


def unused_inputs(question: str, code: str, timeout: float = 10.0) -> list[float]:
    """Numbers of the question that can change without changing what the program prints."""
    numbers = question_numbers(question)
    variants, owner = [code], [None]
    for x in numbers:
        for f in _FACTORS:
            changed = _change(code, x, f)
            if changed is not None:
                variants.append(changed)
                owner.append(x)
    res = run_code(_RUN_ALL.format(variants=json.dumps(variants)), timeout=timeout, mode=MODE)
    try:
        outputs = json.loads(res.stdout)
    except json.JSONDecodeError:
        return numbers  # the check itself failed: do not trust the program
    used = {x for x, out in zip(owner, outputs, strict=True) if out != outputs[0]}
    return [x for x in numbers if x not in used]


def load_solutions(run_dirs: list[Path]) -> tuple[int, list[dict[str, Any]]]:
    """Number of questions in the text runs, and the solved ones, each with its best solution under "solution"."""
    seen: set[str] = set()
    best: dict[str, tuple[float, dict[str, Any], str]] = {}
    for run_dir in run_dirs:
        _, records = load_run(run_dir)
        for r in records:
            seen.add(r["id"])
            for s in r["samples"]:
                error = s["verify"].get("rel_error") or 0.0
                if usable(s) and (r["id"] not in best or error < best[r["id"]][0]):
                    text = clean_solution(s["text"])  # without the thinking block
                    if text and len(text) <= MAX_CHARS:
                        best[r["id"]] = (error, r, text)
    keys = ("id", "split", "template", "family", "difficulty", "unit_mode", "tags", "question", "answer")
    return len(seen), [{**{k: r[k] for k in keys}, "solution": text} for _, (_, r, text) in sorted(best.items())]


def translate(items: list[dict[str, Any]], complete: CompleteFn, out: Path, n: int = 2, concurrency: int = 32,
              progress: bool = True) -> int:
    """Write <out>/results.jsonl; returns the number of questions whose request failed."""
    partial = out / "results.partial.jsonl"
    done = {json.loads(x)["id"] for x in partial.read_text(encoding="utf-8").splitlines()} if partial.exists() else set()
    original = {it["id"]: it["question"] for it in items}
    todo = [{**it, "question": it["question"] + REQUEST.format(solution=it["solution"].strip())}
            for it in items if it["id"] not in done]
    with partial.open("a", encoding="utf-8") as f:
        def save(rec: dict[str, Any]) -> None:
            f.write(json.dumps({**rec, "question": original[rec["id"]]}, ensure_ascii=False) + "\n")
            f.flush()

        failed = 0
        if todo:
            _, stats = evaluate(todo, complete, MODE, n=n, concurrency=concurrency, progress=progress, on_record=save)
            failed = int(stats["failed_items"])

    records = [json.loads(x) for x in partial.read_text(encoding="utf-8").splitlines()]
    jobs = [(r["question"], s) for r in records for s in r["samples"] if s["verify"]["correct"]]

    def inspect(job: tuple[str, dict[str, Any]]) -> None:
        question, sample = job
        sample["unused_inputs"] = unused_inputs(question, extract_code(sample["text"]) or "")

    with ThreadPoolExecutor(12) as pool:
        list(pool.map(inspect, jobs))
    with (out / "results.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    return failed


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path, help="text runs on training questions")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True, help="run folder to write")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--n", type=int, default=2, help="programs per question")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="only the first N solved questions (smoke test)")
    args = ap.parse_args(argv)

    seen, items = load_solutions(args.runs)
    items = items[: args.limit] if args.limit else items
    args.out.mkdir(parents=True, exist_ok=True)
    config = {**vars(args), "runs": [str(r) for r in args.runs], "out": str(args.out), "split": "train", "mode": MODE,
              "tag": "translated", "questions_seen": seen, "questions_solved_in_text": len(items)}
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"{len(items)} of {seen} questions have a verified text solution", file=sys.stderr, flush=True)
    complete = make_openai_client(args.base_url, args.model, args.temperature, 1.0, args.max_tokens,
                                  {"chat_template_kwargs": {"enable_thinking": False}}, None)
    failed = translate(items, complete, args.out, args.n, args.concurrency)
    if failed:
        sys.exit(f"{failed} requests failed; give the same command again to repeat them")


if __name__ == "__main__":
    main()
