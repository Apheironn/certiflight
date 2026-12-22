"""Compare evaluation runs in one markdown table.

    python -m certiflight.report runs/*            # print to the terminal
    python -m certiflight.report runs/* --out reports/stage1_baseline_table.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _pct(x: float) -> str:
    return f"{100 * x:.1f}"


def row(run_dir: Path) -> dict | None:
    cfg_path, sum_path = run_dir / "config.json", run_dir / "summary.json"
    if not (cfg_path.exists() and sum_path.exists()):
        return None
    cfg, s = json.loads(cfg_path.read_text()), json.loads(sum_path.read_text())
    a = s["acc_first_sample"]
    fr = s["failure_reasons"]
    unit_mode = s["by_unit_mode"]
    return {
        "model": cfg["model"].split("/")[-1],
        "mode": cfg["mode"] + (" (think)" if not cfg.get("no_think") else ""),
        "tag": cfg.get("tag") or "–",
        "split": cfg["split"],
        "n": a["n"],
        "acc": f"**{_pct(a['acc'])}** ({_pct(a['ci95'][0])}–{_pct(a['ci95'][1])})",
        "canonical": _pct(unit_mode["canonical"]["acc"]) if "canonical" in unit_mode else "–",
        "mixed": _pct(unit_mode["mixed"]["acc"]) if "mixed" in unit_mode else "–",
        "wrong value": _pct(fr.get("wrong_value", 0)),
        "unit/format": _pct(sum(fr.get(k, 0) for k in ("no_answer", "placeholder", "bad_number", "bad_unit", "dim_mismatch"))),
        "truncated": _pct(s["stats"]["truncated_share"]),
        "tok/sample": f"{s['stats']['tokens_per_sample']:.0f}",
        "tok/s": f"{s['stats']['tokens_per_second']:.0f}",
        "pass@k": ", ".join(f"@{k} {_pct(v)}" for k, v in s.get("pass_at_k", {}).items()) or "–",
    }


def table(run_dirs: list[Path]) -> str:
    rows = [r for d in sorted(run_dirs) if (r := row(d))]
    if not rows:
        return "No runs found.\n"
    rows.sort(key=lambda r: (r["split"], r["model"], r["mode"]))
    cols = list(rows[0])
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    note = (
        "\n`acc` = accuracy % on the first sample with 95 % bootstrap CI. `canonical`/`mixed` = accuracy by unit mode. "
        "`wrong value` and `unit/format` = share of all samples failing for that reason.\n"
    )
    return "\n".join(lines) + "\n" + note


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    md = table([p for p in args.runs if p.is_dir()])
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md)
    print(md)


if __name__ == "__main__":
    main()
