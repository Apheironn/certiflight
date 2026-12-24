"""GRPO with the verifier as reward (stage 3), starting from a merged checkpoint or the base model.

    bash scripts/grpo.sh checkpoints/sft-v1/merged checkpoints/grpo-v1 --max-steps 400

The script above starts the vLLM server, runs this module and stops the server again. vLLM and the trainer live in
different virtual environments, so they only talk over HTTP: before each generation the trainer saves its LoRA
adapter and the server loads it (VLLM_ALLOW_RUNTIME_LORA_UPDATING). Every version gets a new name and a new path,
because vLLM does not drop the prefix cache of an adapter that is reloaded in place.

Questions come from the train split only. --skip 6000 leaves out the questions the distillation set was built from.
--composed data/v1 mixes in composed training questions (`train_comp.jsonl`) and adds `val_comp.jsonl` to the checks.
--mix FILE[:SKIP]=SHARE (repeatable) is the general form: that share of the questions comes from FILE without its first
SKIP lines, and the rest from the train split. --check FILE (repeatable) names the sets for the checks.

Writes <out>/adapter, <out>/merged, <out>/train_config.json, <out>/metrics.json, <out>/val.jsonl (greedy accuracy
on val during training, measured with the code of `certiflight.eval`) and <out>/samples.jsonl (every training
sample with its reward, to audit for reward hacking). A stopped run continues with --resume.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
from pathlib import Path
from typing import Any

from .distill import FORBIDDEN_SPLITS
from .eval import evaluate, make_openai_client
from .prompts import CODE_MODES, SYSTEMS, build_messages
from .reward import score
from .train_sft import _git_commit, end_token, prompt_text, read_jsonl


def load_questions(path: Path, skip: int = 0, limit: int | None = None) -> list[dict[str, Any]]:
    """Training items from `path`, refusing evaluation splits."""
    items = read_jsonl(path)
    bad = {it["split"] for it in items} & set(FORBIDDEN_SPLITS)
    if bad:
        raise SystemExit(f"{path}: contains evaluation split {sorted(bad)}; never train on it")
    items = items[skip:]
    return items[:limit] if limit else items


def mix(single: list[dict[str, Any]], composed: list[dict[str, Any]], share: float, seed: int) -> list[dict[str, Any]]:
    """The largest shuffled mixture in which `share` of the questions are composed; no question is used twice."""
    if not 0 < share < 1:
        raise SystemExit(f"--composed-share must be between 0 and 1, got {share}")
    total = int(min(len(composed) / share, len(single) / (1 - share)))
    n = round(total * share)
    rng = random.Random(seed)
    items = rng.sample(composed, n) + rng.sample(single, total - n)
    rng.shuffle(items)
    return items


def blend(parts: list[tuple[list[dict[str, Any]], float]], seed: int) -> list[dict[str, Any]]:
    """The largest shuffled mixture with these shares; no question is used twice."""
    if any(share <= 0 for _, share in parts) or abs(sum(share for _, share in parts) - 1) > 1e-6:
        raise SystemExit(f"the shares must be positive and add up to 1, got {[share for _, share in parts]}")
    total = min(int(len(items) / share + 1e-6) for items, share in parts)
    rng = random.Random(seed)
    mixed = [it for items, share in parts for it in rng.sample(items, min(len(items), round(total * share)))]
    rng.shuffle(mixed)
    return mixed


def parse_mix(text: str) -> tuple[Path, int, float]:
    """"data/v2/train_new.jsonl:4000=0.5" -> (path, 4000, 0.5)"""
    source, _, share = text.rpartition("=")
    path, _, skip = source.rpartition(":")
    if not (path and skip.isdigit()):
        path, skip = source, "0"
    try:
        return Path(path), int(skip), float(share)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected FILE[:SKIP]=SHARE, got {text!r}") from None


class PolicyServer:
    """The vLLM server that generates with the current policy (a LoRA adapter on top of the start checkpoint)."""

    def __init__(self, base_url: str, adapter_dir: Path, timeout: float = 1800.0):
        self.root = base_url.rstrip("/")
        self.adapter_dir = adapter_dir.resolve()
        self.timeout = timeout
        self.name: str | None = None
        self.step: int | None = None

    def post(self, path: str, body: dict[str, Any]) -> bytes:
        req = urllib.request.Request(self.root + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"{path}: HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:500]}") from e

    def sync(self, step: int, save: Callable[[str], Any]) -> None:
        """Load the adapter of this step, unless the server already has it, and drop the previous one."""
        if self.step == step:
            return
        name, path = f"policy-{step}", self.adapter_dir / f"step-{step}"
        save(str(path))
        old = self.name
        if old is not None:
            self.post("/v1/unload_lora_adapter", {"lora_name": old})
        self.post("/v1/load_lora_adapter", {"lora_name": name, "lora_path": str(path)})
        if old is not None:
            shutil.rmtree(self.adapter_dir / f"step-{self.step}", ignore_errors=True)
        self.name, self.step = name, step

    def generate(self, prompts: list[list[int]], max_tokens: int, temperature: float,
                 stop_token_ids: list[int]) -> tuple[list[list[int]], list[list[float]]]:
        """One completion per entry of `prompts`; equal neighbours are sent as one request with n samples."""
        groups = [(key, len(list(same))) for key, same in groupby(prompts)]

        def request(group: tuple[list[int], int]) -> list[dict[str, Any]]:
            prompt, n = group
            payload = json.loads(self.post("/v1/completions", {
                "model": self.name, "prompt": prompt, "n": n, "max_tokens": max_tokens, "temperature": temperature,
                "logprobs": 0, "return_token_ids": True, "stop_token_ids": stop_token_ids,
            }))
            choices = sorted(payload["choices"], key=lambda c: c["index"])
            if len(choices) != n:
                raise RuntimeError(f"asked for {n} samples, got {len(choices)}")
            return choices

        with ThreadPoolExecutor(max_workers=max(1, len(groups))) as pool:
            choices = [c for group in pool.map(request, groups) for c in group]
        ids = [c["token_ids"] for c in choices]
        logprobs = [c["logprobs"]["token_logprobs"] for c in choices]
        for i, lp in zip(ids, logprobs, strict=True):
            if not i or len(i) != len(lp):
                raise RuntimeError(f"server returned {len(i)} token ids and {len(lp)} logprobs for one sample")
        return ids, logprobs


def make_rollout(server: PolicyServer, tokenizer: Any, max_tokens: int, temperature: float) -> Callable:
    stop = [tokenizer.convert_tokens_to_ids(end_token(tokenizer))]

    def rollout(prompts: list[list[dict[str, str]]], trainer: Any) -> dict[str, Any]:
        t0 = time.perf_counter()
        server.sync(trainer.state.global_step, trainer.accelerator.unwrap_model(trainer.model).save_pretrained)
        t1 = time.perf_counter()
        prompt_ids = [tokenizer(prompt_text(tokenizer, p), add_special_tokens=False)["input_ids"] for p in prompts]
        completion_ids, logprobs = server.generate(prompt_ids, max_tokens, temperature, stop)
        wall = time.perf_counter() - t1
        metrics = trainer._metrics["train" if trainer.model.training else "eval"]
        metrics["time/sync"].append(t1 - t0)
        metrics["time/generate"].append(wall)
        metrics["generate/tokens_per_second"].append(sum(map(len, completion_ids)) / wall)
        return {"prompt_ids": prompt_ids, "completion_ids": completion_ids, "logprobs": logprobs}

    return rollout


def make_reward(tokenizer: Any, samples_path: Path, mode: str = "cot", workers: int = 8) -> Callable:
    def verifier_reward(prompts, completions, completion_ids, item, trainer_state, log_metric, **kwargs):
        rewards = []
        t0 = time.perf_counter()
        items = [json.loads(raw) for raw in item]
        texts = [tokenizer.decode(ids, skip_special_tokens=True) for ids in completion_ids]
        with ThreadPoolExecutor(workers if mode in CODE_MODES else 1) as pool:  # programs run in their own processes
            scores = list(pool.map(lambda text, it: score(text, it, mode), texts, items))
        log_metric("time/reward", time.perf_counter() - t0)
        with samples_path.open("a", encoding="utf-8") as f:
            graded = []
            for ids, it, text, (reward, result) in zip(completion_ids, items, texts, scores, strict=True):
                rewards.append(reward)
                graded.append((it["id"], result.correct))
                f.write(json.dumps({"step": trainer_state.global_step, "id": it["id"], "template": it["template"],
                                    "reward": reward, "reason": result.reason, "tokens": len(ids), "text": text},
                                   ensure_ascii=False) + "\n")
        groups = [[ok for _, ok in g] for _, g in groupby(graded, key=lambda x: x[0])]
        log_metric("reward/correct", sum(ok for _, ok in graded) / len(graded))
        composed = [ok for it, (_, ok) in zip(items, graded, strict=True) if it["split"] == "train_comp"]
        if composed:
            log_metric("reward/correct_composed", sum(composed) / len(composed))
        solvable = [r.reason == "refused" for it, (_, r) in zip(items, scores, strict=True) if not it["answer"].get("unsolvable")]
        if len(solvable) < len(items):
            log_metric("reward/refused_solvable", sum(solvable) / max(1, len(solvable)))
        log_metric("reward/groups_mixed", sum(any(g) and not all(g) for g in groups) / len(groups))
        log_metric("reward/groups_all_wrong", sum(not any(g) for g in groups) / len(groups))
        return rewards

    return verifier_reward


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="start checkpoint; the vLLM server must serve the same one")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("data/v0"))
    ap.add_argument("--mode", choices=list(SYSTEMS), default="cot", help="prompt and answer format")
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--skip", type=int, default=6000, help="leave out the first N training questions")
    ap.add_argument("--limit", type=int, default=None, help="use at most N questions after --skip")
    ap.add_argument("--composed", type=Path, default=None, metavar="DIR", help="also train on DIR/train_comp.jsonl")
    ap.add_argument("--composed-share", type=float, default=0.5, help="share of composed questions with --composed")
    ap.add_argument("--mix", type=parse_mix, action="append", default=[], metavar="FILE[:SKIP]=SHARE")
    ap.add_argument("--check", type=Path, action="append", default=[], metavar="FILE", help="sets for the checks instead of val")
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--max-hours", type=float, default=8.0, help="stop cleanly after this many hours of training")
    ap.add_argument("--prompts-per-step", type=int, default=16)
    ap.add_argument("--group-size", type=int, default=8, help="samples per question (G)")
    ap.add_argument("--batch-size", type=int, default=4, help="samples per forward/backward pass")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup", type=int, default=10, help="linear warm-up steps, constant afterwards")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=1536, help="per sample, as in the evaluation")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--eval-every", type=int, default=50, help="steps between val checks and checkpoints")
    ap.add_argument("--eval-limit", type=int, default=200, help="val items per check; 0 turns the checks off")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="continue from the last checkpoint in <out>/trainer")
    ap.add_argument("--no-merge", action="store_true", help="save only the LoRA adapter")
    args = ap.parse_args(argv)

    n_samples = args.prompts_per_step * args.group_size
    if n_samples % args.batch_size:
        ap.error(f"{n_samples} samples per step is not a multiple of --batch-size {args.batch_size}")
    if args.mix and args.composed:
        ap.error("use either --mix or --composed")
    if (args.out / "trainer").exists() and not args.resume:
        ap.error(f"{args.out} already holds a run; choose another --out or continue it with --resume")

    os.environ.setdefault("TRL_EXPERIMENTAL_SILENCE", "1")
    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
        from trl import GRPOConfig, GRPOTrainer
    except ImportError as e:
        sys.exit(f"{e}. Install the training extra in the training venv: pip install -e '.[train]'")

    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    items = load_questions(args.data / "train.jsonl", args.skip, args.limit)
    if args.composed:
        items = mix(items, load_questions(args.composed / "train_comp.jsonl"), args.composed_share, args.seed)
    if args.mix:
        parts = [(load_questions(path, skip), share) for path, skip, share in args.mix]
        rest = 1 - sum(share for _, share in parts)
        items = blend(parts + ([(items, rest)] if rest > 1e-6 else []), args.seed)
    if len(items) < args.prompts_per_step:
        sys.exit(f"only {len(items)} training questions left")
    val_sets = {"val": args.data / "val.jsonl", **({"val_comp": args.composed / "val_comp.jsonl"} if args.composed else {})}
    if args.check:
        val_sets = {p.stem: p for p in args.check}
    val_items = {k: read_jsonl(p, args.eval_limit) for k, p in val_sets.items()} if args.eval_limit else {}
    print(f"{len(items)} training questions, val items: { {k: len(v) for k, v in val_items.items()} }", file=sys.stderr)
    dataset = Dataset.from_list([{"prompt": build_messages(it, args.mode), "item": json.dumps(it)} for it in items])

    args.out.mkdir(parents=True, exist_ok=True)
    run_config = {
        **json.loads(json.dumps(vars(args), default=str)),
        "train_questions": len(items), "git_commit": _git_commit(), "bf16": bf16,
    }
    (args.out / "train_config.json").write_text(json.dumps(run_config, indent=2) + "\n")
    server = PolicyServer(args.base_url, args.out / "policy")

    class Trainer(GRPOTrainer):
        """Also logs how far the server's logprobs are from the trainer's: near zero if both run the same policy."""

        def _get_per_token_logps_and_entropies(self, *a, **k):
            out = super()._get_per_token_logps_and_entropies(*a, **k)
            self._last_logps = out[0].detach()
            return out

        def _compute_loss(self, model, inputs):
            loss = super()._compute_loss(model, inputs)
            mask = inputs["completion_mask"].bool()
            gap = (self._last_logps - inputs["sampling_per_token_logps"]).abs()[mask].mean().item()
            self._metrics["train" if self.model.training else "eval"]["sampling/logprob_gap"].append(gap)
            return loss

    def check_val(trainer: Any) -> None:
        step = trainer.state.global_step
        server.sync(step, trainer.accelerator.unwrap_model(trainer.model).save_pretrained)
        complete = make_openai_client(server.root + "/v1", server.name, 0.0, 1.0, args.max_tokens,
                                      {"chat_template_kwargs": {"enable_thinking": False}}, None)
        for name, its in val_items.items():
            records, stats = evaluate(its, complete, args.mode, progress=False)
            acc = sum(r["samples"][0]["verify"]["correct"] for r in records) / len(records)
            refused = sum(r["samples"][0]["verify"]["reason"] == "refused" for r in records)
            row = {"step": step, "set": name, "val_accuracy": acc, "refused_solvable": refused, "tokens_per_sample": stats["tokens_per_sample"],
                   "failed_items": stats["failed_items"]}
            with (args.out / "val.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"val: {json.dumps(row)}", file=sys.stderr, flush=True)

    class Hooks(TrainerCallback):
        def on_train_begin(self, targs, state, control, **kwargs):
            self.t0 = time.perf_counter()
            if val_items and state.global_step == 0:
                check_val(trainer)

        def on_step_end(self, targs, state, control, **kwargs):
            if time.perf_counter() - self.t0 > args.max_hours * 3600 and not control.should_training_stop:
                print(f"--max-hours {args.max_hours} reached at step {state.global_step}", file=sys.stderr, flush=True)
                control.should_training_stop = control.should_save = True
            last = control.should_training_stop or state.global_step >= state.max_steps
            if val_items and (state.global_step % args.eval_every == 0 or last):
                check_val(trainer)
            return control

    config = GRPOConfig(
        output_dir=str(args.out / "trainer"),
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=n_samples // args.batch_size,
        num_generations=args.group_size,
        max_completion_length=args.max_tokens,
        temperature=args.temperature,
        chat_template_kwargs={"enable_thinking": False},
        learning_rate=args.lr,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=args.warmup,
        weight_decay=0.0,
        max_grad_norm=1.0,
        beta=0.0,
        bf16=bf16,
        activation_checkpointing=True,
        logging_steps=1,
        save_strategy="steps",
        save_steps=args.eval_every,
        report_to="none",
        seed=args.seed,
        use_cpu=not cuda,
    )
    trainer = Trainer(
        model=AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16 if bf16 else torch.float32, attn_implementation="sdpa"),
        args=config,
        train_dataset=dataset,
        processing_class=tokenizer,
        reward_funcs=make_reward(tokenizer, args.out / "samples.jsonl", args.mode),
        rollout_func=make_rollout(server, tokenizer, args.max_tokens, args.temperature),
        # No dropout: the policy that is trained must be the one that generated the samples.
        peft_config=LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0,
                               target_modules="all-linear", task_type="CAUSAL_LM"),
        callbacks=[Hooks()],
    )
    trainer.model.print_trainable_parameters()

    t0 = time.perf_counter()
    result = trainer.train(resume_from_checkpoint=True if args.resume else None)
    metrics: dict[str, Any] = {**result.metrics, "wall_seconds": time.perf_counter() - t0,
                               "steps": trainer.state.global_step, "log_history": trainer.state.log_history}
    if cuda:
        metrics["peak_gpu_memory_gb"] = torch.cuda.max_memory_allocated() / 2**30
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    trainer.save_model(str(args.out / "adapter"))
    tokenizer.save_pretrained(str(args.out / "adapter"))
    if not args.no_merge:
        merged = trainer.accelerator.unwrap_model(trainer.model).merge_and_unload()
        merged.save_pretrained(str(args.out / "merged"))
        tokenizer.save_pretrained(str(args.out / "merged"))
    print(f"\nDone: {metrics['steps']} steps in {metrics['wall_seconds'] / 60:.1f} min -> {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
