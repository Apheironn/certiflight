"""Generate the Certiflight dataset splits as JSONL.

    python -m certiflight.generate --out data/v0
    python -m certiflight.generate --preview 2          # print 2 samples per template

Splits
  test_ood  held-out templates only (never seen in training)
  test_id   training templates, fresh samples
  val       training templates, fresh samples
  train     training templates

Splits are generated in that order and deduplicated by question text, so a
test question can never also appear in train. Each split uses its own seed
stream, so test sets stay identical when you change the train size.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from . import __version__
from .templates import HELDOUT_TEMPLATES, TRAIN_TEMPLATES, Template, instantiate

SPLIT_ORDER = ("test_ood", "test_id", "val", "train")


def _seed(*parts: Any) -> int:
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _qhash(question: str) -> str:
    return hashlib.sha1(" ".join(question.lower().split()).encode()).hexdigest()


def generate_split(
    split: str,
    templates: dict[str, Template],
    n: int,
    seed: int,
    mixed_prob: float,
    seen: set[str],
) -> list[dict[str, Any]]:
    """Round-robin over templates so every template is equally represented."""
    ids = sorted(templates)
    items: list[dict[str, Any]] = []
    counter = 0
    duplicates = 0
    while len(items) < n:
        tid = ids[counter % len(ids)]
        rng = random.Random(_seed(seed, split, tid, counter))
        counter += 1
        mixed = rng.random() < mixed_prob
        item = instantiate(templates[tid], rng, mixed_units=mixed)
        h = _qhash(item["question"])
        if h in seen:
            duplicates += 1
            if duplicates > 10 * n + 1000:
                raise RuntimeError(f"{split}: too many duplicates, template space exhausted")
            continue
        seen.add(h)
        item = {"id": f"{split}-{len(items):06d}", "split": split, **item}
        items.append(item)
    if split == "train":
        random.Random(_seed(seed, "shuffle")).shuffle(items)
    return items


def build(out: Path, seed: int, sizes: dict[str, int], mixed_prob: float) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    manifest: dict[str, Any] = {
        "generator_version": __version__,
        "seed": seed,
        "mixed_unit_prob": mixed_prob,
        "train_templates": sorted(TRAIN_TEMPLATES),
        "heldout_templates": sorted(HELDOUT_TEMPLATES),
        "splits": {},
    }
    for split in SPLIT_ORDER:
        templates = HELDOUT_TEMPLATES if split == "test_ood" else TRAIN_TEMPLATES
        items = generate_split(split, templates, sizes[split], seed, mixed_prob, seen)
        path = out / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        manifest["splits"][split] = {
            "file": path.name,
            "n": len(items),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "per_template": dict(sorted(Counter(i["template"] for i in items).items())),
            "per_difficulty": dict(sorted(Counter(i["difficulty"] for i in items).items())),
            "unit_mode": dict(Counter(i["unit_mode"] for i in items)),
        }
        print(f"{split:9s} {len(items):6d} items -> {path}", file=sys.stderr)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def preview(n: int, seed: int, mixed_prob: float) -> None:
    for tid, t in {**TRAIN_TEMPLATES, **HELDOUT_TEMPLATES}.items():
        split = "test_ood" if tid in HELDOUT_TEMPLATES else "train"
        print(f"=== {tid}  [{t.family}, base difficulty {t.difficulty}, {split}]")
        for k in range(n):
            rng = random.Random(_seed(seed, "preview", tid, k))
            item = instantiate(t, rng, mixed_units=rng.random() < mixed_prob)
            print(f"  Q: {item['question']}")
            print(f"  A: {item['answer']['text']}   (difficulty {item['difficulty']})")
        print()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/v0"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train", type=int, default=20_000)
    ap.add_argument("--val", type=int, default=500)
    ap.add_argument("--test-id", type=int, default=1_000)
    ap.add_argument("--test-ood", type=int, default=1_000)
    ap.add_argument("--mixed-prob", type=float, default=0.5, help="share of items that may use non-canonical units")
    ap.add_argument("--preview", type=int, default=0, metavar="N", help="print N samples per template and exit")
    args = ap.parse_args(argv)

    if args.preview:
        preview(args.preview, args.seed, args.mixed_prob)
        return
    sizes = {"train": args.train, "val": args.val, "test_id": args.test_id, "test_ood": args.test_ood}
    build(args.out, args.seed, sizes, args.mixed_prob)


if __name__ == "__main__":
    main()
