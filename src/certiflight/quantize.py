"""Quantise a trained checkpoint with llm-compressor. Runs in its own venv (extra `quantize`).

    python -m certiflight.quantize --model checkpoints/grpo-v1/merged --scheme awq \
        --samples checkpoints/grpo-v1/samples.jsonl --out checkpoints/grpo-v1-awq

Schemes: fp8 (8-bit float weights and activations, no calibration), awq and gptq (4-bit weights).
The 4-bit schemes are calibrated on the model's own correct solutions to *training* questions, taken from the
samples GRPO logged. Evaluation questions are refused.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

from .prompts import build_messages
from .train_sft import prompt_text

SCHEMES = ("fp8", "awq", "gptq")


def calibration_rows(samples: Path, train: Path, n: int, last_steps: int = 100, seed: int = 0) -> list[dict[str, str]]:
    """n correct (question, solution) pairs from the last steps, at most one per question."""
    rows = [json.loads(line) for line in samples.read_text(encoding="utf-8").splitlines()]
    first = max(r["step"] for r in rows) - last_steps
    by_id = {r["id"]: r["text"] for r in rows if r["step"] > first and r["reason"] == "ok"}
    if bad := [i for i in by_id if not i.startswith("train-")]:
        raise ValueError(f"calibration may only use training questions, found {bad[0]}")
    questions = {}
    for line in train.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        if item["id"] in by_id:
            questions[item["id"]] = item["question"]
    ids = sorted(questions)
    random.Random(seed).shuffle(ids)
    return [{"question": questions[i], "solution": by_id[i]} for i in ids[:n]]


def recipe(scheme: str) -> Any:
    if scheme == "fp8":
        from llmcompressor.modifiers.quantization import QuantizationModifier

        return QuantizationModifier(targets="Linear", scheme="FP8_DYNAMIC", ignore=["lm_head"])
    if scheme == "gptq":
        from llmcompressor.modifiers.gptq import GPTQModifier

        return GPTQModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"])
    import torch
    from llmcompressor.modifiers.quantization import QuantizationModifier
    from llmcompressor.modifiers.transform.awq import AWQModifier

    # The scale search caches activations; on the GPU they do not fit in 16 GB.
    return [AWQModifier(offload_device=torch.device("cpu")),
            QuantizationModifier(targets="Linear", scheme="W4A16_ASYM", ignore=["lm_head"])]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--scheme", choices=SCHEMES, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--samples", type=Path, help="samples.jsonl of the GRPO run (4-bit schemes)")
    ap.add_argument("--train", type=Path, default=Path("data/v0/train.jsonl"))
    ap.add_argument("--n", type=int, default=256, help="calibration examples")
    ap.add_argument("--max-length", type=int, default=2048)
    args = ap.parse_args(argv)
    if args.out.exists():
        ap.error(f"{args.out} exists already")
    if args.scheme != "fp8" and not args.samples:
        ap.error("--samples is required for the 4-bit schemes")

    from llmcompressor import oneshot
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype="auto")
    t0 = time.perf_counter()
    data: dict[str, Any] = {}
    if args.scheme != "fp8":
        from datasets import Dataset

        rows = calibration_rows(args.samples, args.train, args.n)
        texts = [prompt_text(tokenizer, build_messages(r, "cot")) + r["solution"] for r in rows]
        encoded = tokenizer(texts, truncation=True, max_length=args.max_length, add_special_tokens=False)
        data = {"dataset": Dataset.from_dict(dict(encoded)), "max_seq_length": args.max_length,
                "num_calibration_samples": len(texts)}
        print(f"{len(texts)} calibration examples, {sum(map(len, encoded['input_ids'])) / len(texts):.0f} tokens each")
    oneshot(model=model, recipe=recipe(args.scheme), **data)
    model.save_pretrained(args.out, save_compressed=True)
    tokenizer.save_pretrained(args.out)
    size = sum(f.stat().st_size for f in args.out.glob("*.safetensors")) / 1e9
    print(f"Done: {args.scheme} in {(time.perf_counter() - t0) / 60:.1f} min, {size:.2f} GB -> {args.out}")


if __name__ == "__main__":
    main()
