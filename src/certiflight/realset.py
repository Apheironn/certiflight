"""Build the real-question test set from official GATE exam papers.

    python -m certiflight.realset          # real/gate_index.json + data/real/gate_texts.json -> data/real/gate.jsonl

GATE is the Indian national engineering exam (https://gate2026.iitg.ac.in has the papers and answer keys). The index
in this repository holds question numbers, units, accepted answer ranges and labels. The question texts belong to the
organising institutes and are not published here: `data/real/gate_texts.json` maps each id to its text, transcribed
from the official PDF. These items are for testing only and must never be used for training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from .units import display_unit

INDEX = Path("real/gate_index.json")
TEXTS = Path("data/real/gate_texts.json")
OUT = Path("data/real/gate.jsonl")


def build_item(entry: dict[str, Any], text: str) -> dict[str, Any]:
    unit = entry["unit"]
    lo, hi = entry["ranges"][0]
    how = "as a dimensionless number" if unit == "dimensionless" else f"in {display_unit(unit)}"
    return {
        "id": entry["id"],
        "split": "gate",
        "template": f"gate_{entry['year']}",
        "family": entry["paper"],
        "difficulty": 0,
        "unit_mode": "canonical",
        "question": f"{text} Give the answer {how}.",
        "answer": {"value": (lo + hi) / 2, "unit": unit, "ranges": entry["ranges"], "decimals": entry["decimals"]},
        "tags": ["covered" if entry["covered"] else "not_covered"],
    }


def build(index: Path, texts: Path, out: Path) -> list[dict[str, Any]]:
    entries = json.loads(index.read_text(encoding="utf-8"))
    by_id = json.loads(texts.read_text(encoding="utf-8"))
    missing = [e["id"] for e in entries if e["id"] not in by_id]
    if missing:
        sys.exit(f"{len(missing)} question texts missing from {texts}, for example {missing[:3]}")
    items = [build_item(e, by_id[e["id"]]) for e in entries]
    lines = "".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items)
    out.write_text(lines, encoding="utf-8")
    manifest = {"splits": {"gate": {"file": out.name, "n": len(items),
                                    "sha256": hashlib.sha256(out.read_bytes()).hexdigest()}}}
    (out.parent / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return items


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", type=Path, default=INDEX)
    ap.add_argument("--texts", type=Path, default=TEXTS)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    print(f"{len(build(args.index, args.texts, args.out))} items -> {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
