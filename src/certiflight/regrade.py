"""Re-grade saved runs with the current verifier, without calling the model again.

    python -m certiflight.regrade runs/*
    python -m certiflight.regrade runs/*pot* --rerun-code    # also re-extract and re-run PoT programs

Rewrites results.jsonl, summary.json and summary.md in place and prints accuracy
before -> after. By default PoT samples are re-graded from the stored program output;
with --rerun-code the program is extracted again from the model's text and executed.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .eval import summary_markdown
from .metrics import compute_summary
from .sandbox import extract_code, run_code, strip_thinking
from .verify import check


def _rerun(sample: dict, timeout: float) -> None:
    code = extract_code(sample["text"])
    sample["exec"] = None if code is None else run_code(code, timeout=timeout).to_dict()


def regrade_run(run_dir: Path, rerun_code: bool = False, workers: int = 8) -> tuple[float, float]:
    cfg = json.loads((run_dir / "config.json").read_text())
    old = json.loads((run_dir / "summary.json").read_text())
    records = [json.loads(line) for line in (run_dir / "results.jsonl").read_text().splitlines() if line.strip()]
    if rerun_code and cfg["mode"] == "pot":
        samples = [s for r in records for s in r["samples"]]
        timeout = float(cfg.get("exec_timeout", 10.0))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(lambda s: _rerun(s, timeout), samples))
    for r in records:
        item = {"answer": r["answer"]}
        for s in r["samples"]:
            if s.get("finish_reason") == "error":  # the request failed; there is nothing to grade
                continue
            if cfg["mode"] == "pot" and s.get("exec"):
                text = s["exec"]["stdout"]
            else:
                text = strip_thinking(s["text"])
            s["verify"] = check(text, item).to_dict()
    summary = compute_summary(records)
    summary["stats"] = old["stats"]
    with (run_dir / "results.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (run_dir / "summary.md").write_text(summary_markdown(cfg, summary))
    return old["acc_first_sample"]["acc"], summary["acc_first_sample"]["acc"]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--rerun-code", action="store_true", help="re-extract and re-execute PoT programs")
    args = ap.parse_args(argv)
    for d in args.runs:
        if not (d / "results.jsonl").exists():
            continue
        before, after = regrade_run(d, rerun_code=args.rerun_code)
        print(f"{d.name}: {100 * before:.1f} % -> {100 * after:.1f} %", file=sys.stderr)


if __name__ == "__main__":
    main()
