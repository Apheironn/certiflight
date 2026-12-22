"""Show graded samples from a run, to see why answers fail.

    python -m certiflight.inspect_run runs/<run> --reason bad_unit --n 10
    python -m certiflight.inspect_run runs/<run> --reason wrong_value --template stall_speed --tail 600
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--reason", help="ok | no_answer | placeholder | bad_number | bad_unit | dim_mismatch | wrong_value")
    ap.add_argument("--template")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--tail", type=int, default=300, help="characters of the response end to show (0 = none)")
    ap.add_argument("--errors", action="store_true", help="count PoT program errors by type (last stderr line)")
    args = ap.parse_args(argv)

    records = [json.loads(line) for line in (args.run / "results.jsonl").read_text().splitlines()]
    if args.errors:
        errors: Counter[str] = Counter()
        for r in records:
            for s in r["samples"]:
                ex = s.get("exec")
                if ex and ex["returncode"] not in (0, None):
                    last = ex["stderr"].strip().splitlines()[-1] if ex["stderr"].strip() else "<no stderr>"
                    errors[last[:90]] += 1
                elif ex and ex["timed_out"]:
                    errors["<timeout>"] += 1
        print(f"PoT program errors ({sum(errors.values())} of {sum(len(r['samples']) for r in records)} samples):")
        for k, c in errors.most_common(15):
            print(f"  {c:4d}  {k}")
        return
    shown = 0
    raw_counter: Counter[str] = Counter()
    for r in records:
        if args.template and r["template"] != args.template:
            continue
        for s in r["samples"]:
            v = s["verify"]
            if args.reason and v["reason"] != args.reason:
                continue
            raw_counter[(v.get("unit_given") or v.get("raw") or "<none>")[:40]] += 1
            if shown >= args.n:
                continue
            shown += 1
            print(f"--- {r['id']}  {r['template']}  reason={v['reason']}  finish={s['finish_reason']}")
            print(f"expected : {r['answer']['text']}")
            print(f"raw      : {v.get('raw')!r}")
            print(f"unit     : {v.get('unit_given')!r}   value: {v.get('value')}   rel_err: {v.get('rel_error')}")
            if s.get("exec"):
                print(f"exec     : rc={s['exec']['returncode']} timeout={s['exec']['timed_out']} "
                      f"stderr={s['exec']['stderr'][-200:]!r}")
            if args.tail:
                print("tail     :", repr(s["text"][-args.tail:]))
    print(f"\nMost common unit/raw strings among matching samples ({sum(raw_counter.values())} total):")
    for k, c in raw_counter.most_common(15):
        print(f"  {c:4d}  {k!r}")


if __name__ == "__main__":
    main()
