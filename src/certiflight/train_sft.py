"""LoRA SFT of the student on the verified teacher solutions (distillation, stage 2).

    python -m certiflight.train_sft --model Qwen/Qwen3-1.7B --data data/distill/v1 --out checkpoints/sft-v1

Each example is tokenised exactly as the model sees it at evaluation time: the system and user turns go
through the model's own chat template with add_generation_prompt and enable_thinking=False (what vLLM does
with `--no-think`), and the assistant solution follows, closed by the end-of-turn token. Only the solution
tokens carry loss. Examples longer than --max-length are dropped, not truncated, so no target loses its
ANSWER line.

Writes <out>/adapter (LoRA weights), <out>/merged (a full model that vLLM can serve, unless --no-merge),
<out>/train_config.json and <out>/metrics.json. Needs the `train` extra: pip install -e '.[train]'.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

END_OF_TURN = "<|im_end|>"


def read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows if limit is None else rows[:limit]


def end_token(tokenizer: Any) -> str:
    """The token that ends an assistant turn: <|im_end|> for ChatML models such as Qwen3, else EOS."""
    return END_OF_TURN if END_OF_TURN in tokenizer.get_vocab() else tokenizer.eos_token


def prompt_text(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def encode(tokenizer: Any, row: dict[str, Any]) -> dict[str, list[int]]:
    """input_ids for prompt + solution, and completion_mask marking the solution tokens."""
    messages = row["messages"]
    if messages[-1]["role"] != "assistant":
        raise ValueError(f"{row.get('id')}: last message must be the assistant solution")
    prompt_ids = tokenizer(prompt_text(tokenizer, messages[:-1]), add_special_tokens=False)["input_ids"]
    completion_ids = tokenizer(messages[-1]["content"] + end_token(tokenizer), add_special_tokens=False)["input_ids"]
    return {
        "input_ids": prompt_ids + completion_ids,
        "completion_mask": [0] * len(prompt_ids) + [1] * len(completion_ids),
    }


def tokenize_rows(tokenizer: Any, rows: list[dict[str, Any]], max_length: int) -> tuple[list[dict], dict[str, Any]]:
    kept, lengths, dropped = [], [], 0
    for row in rows:
        enc = encode(tokenizer, row)
        n = len(enc["input_ids"])
        if n > max_length:
            dropped += 1
            continue
        kept.append(enc)
        lengths.append(n)
    lengths.sort()
    stats = {
        "examples": len(kept),
        "dropped_too_long": dropped,
        "tokens": sum(lengths),
        "completion_tokens": sum(sum(e["completion_mask"]) for e in kept),
        "length_p50": lengths[len(lengths) // 2] if lengths else 0,
        "length_p95": lengths[int(len(lengths) * 0.95)] if lengths else 0,
        "length_max": lengths[-1] if lengths else 0,
    }
    return kept, stats


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B", help="HF id or local path of the student")
    ap.add_argument("--data", type=Path, default=Path("data/distill/v1"), help="folder with train.jsonl, val.jsonl")
    ap.add_argument("--out", type=Path, default=Path("checkpoints/sft-v1"))
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=4, help="per step; effective batch = this x --grad-accum")
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--warmup", type=float, default=0.03, help="share of steps for linear warm-up")
    ap.add_argument("--eval-every", type=int, default=50, help="steps between validation-loss checks")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="use only the first N training examples (smoke test)")
    ap.add_argument("--max-steps", type=int, default=-1, help="stop after N optimizer steps (smoke test)")
    ap.add_argument("--no-merge", action="store_true", help="save only the LoRA adapter")
    ap.add_argument("--no-gradient-checkpointing", action="store_true")
    args = ap.parse_args(argv)

    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import SFTConfig, SFTTrainer
    except ImportError as e:
        sys.exit(f"{e}. Install the training extra in the training venv: pip install -e '.[train]'")

    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_rows = read_jsonl(args.data / "train.jsonl", args.limit)
    val_path = args.data / "val.jsonl"
    val_rows = read_jsonl(val_path) if val_path.exists() else []
    train, train_stats = tokenize_rows(tokenizer, train_rows, args.max_length)
    val, val_stats = tokenize_rows(tokenizer, val_rows, args.max_length)
    print(f"train: {json.dumps(train_stats)}\nval:   {json.dumps(val_stats)}", file=sys.stderr)
    if not train:
        sys.exit("no training examples left")

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16 if bf16 else torch.float32, attn_implementation="sdpa"
    )
    peft_config = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        target_modules="all-linear", task_type="CAUSAL_LM",
    )
    config = SFTConfig(
        output_dir=str(args.out / "trainer"),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=args.warmup,
        weight_decay=0.0,
        max_grad_norm=1.0,
        bf16=bf16,
        activation_checkpointing=not args.no_gradient_checkpointing,
        train_sampling_strategy="group_by_length",
        max_length=args.max_length,
        completion_only_loss=True,
        logging_steps=10,
        logging_first_step=True,
        eval_strategy="steps" if val else "no",
        eval_steps=args.eval_every if val else None,
        save_strategy="steps",
        save_steps=args.eval_every * 4,
        save_total_limit=2,
        save_only_model=True,
        report_to="none",
        seed=args.seed,
        use_cpu=not cuda,
    )
    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=Dataset.from_list(train),
        eval_dataset=Dataset.from_list(val) if val else None,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.model.print_trainable_parameters()

    t0 = time.perf_counter()
    result = trainer.train()
    wall = time.perf_counter() - t0
    metrics: dict[str, Any] = {**result.metrics, "wall_seconds": wall,
                               "train_tokens_per_second": train_stats["tokens"] * args.epochs / wall}
    if val:
        metrics.update(trainer.evaluate())
    if cuda:
        metrics["peak_gpu_memory_gb"] = torch.cuda.max_memory_allocated() / 2**30

    args.out.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(args.out / "adapter"))
    tokenizer.save_pretrained(str(args.out / "adapter"))
    if not args.no_merge:
        merged = trainer.model.merge_and_unload()
        merged.save_pretrained(str(args.out / "merged"))
        tokenizer.save_pretrained(str(args.out / "merged"))

    run_config = {
        **{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "train_data": train_stats,
        "val_data": val_stats,
        "git_commit": _git_commit(),
        "bf16": bf16,
        "end_token": end_token(tokenizer),
    }
    (args.out / "train_config.json").write_text(json.dumps(run_config, indent=2) + "\n")
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"\nDone in {wall / 60:.1f} min. train loss {metrics.get('train_loss', float('nan')):.4f}, "
          f"val loss {metrics.get('eval_loss', float('nan')):.4f} -> {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
