"""Smoke tests for the SFT script with a tiny random Qwen3 model and a Qwen3-style tokenizer built locally."""

import json
import random

import pytest

pytest.importorskip("trl")
pytest.importorskip("peft")

from certiflight.prompts import build_messages  # noqa: E402
from certiflight.templates import TRAIN_TEMPLATES, instantiate  # noqa: E402


def _rows(n):
    tids = sorted(TRAIN_TEMPLATES)
    rows = []
    for i in range(n):
        item = instantiate(TRAIN_TEMPLATES[tids[i % len(tids)]], random.Random(i), mixed_units=False)
        solution = f"Step 1: use the formula.\nStep 2: compute.\nANSWER: {item['answer']['text']}"
        rows.append({"id": f"x-{i}", "messages": build_messages(item, "cot") + [
            {"role": "assistant", "content": solution}]})
    return rows


def test_encoding_matches_the_inference_prompt(tiny_model):
    from transformers import AutoTokenizer

    from certiflight.train_sft import encode, prompt_text

    tok = AutoTokenizer.from_pretrained(tiny_model)
    row = _rows(1)[0]
    enc = encode(tok, row)
    n_prompt = enc["completion_mask"].index(1)
    prompt = tok.decode(enc["input_ids"][:n_prompt])
    # exactly what vLLM renders for an eval request with enable_thinking=False
    assert prompt == prompt_text(tok, row["messages"][:-1])
    assert prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    completion = tok.decode(enc["input_ids"][n_prompt:])
    assert completion == row["messages"][-1]["content"] + "<|im_end|>"
    assert sum(enc["completion_mask"]) == len(enc["input_ids"]) - n_prompt
    # and the same text as the full conversation rendered by the chat template
    full = tok.apply_chat_template(row["messages"], tokenize=False, enable_thinking=False)
    assert full.startswith(prompt + completion)


def test_too_long_examples_are_dropped(tiny_model):
    from transformers import AutoTokenizer

    from certiflight.train_sft import tokenize_rows

    tok = AutoTokenizer.from_pretrained(tiny_model)
    rows = _rows(4)
    rows[0]["messages"][-1]["content"] += " filler" * 3000
    kept, stats = tokenize_rows(tok, rows, max_length=2048)
    assert stats["examples"] == 3 and stats["dropped_too_long"] == 1 and len(kept) == 3


def test_training_end_to_end(tiny_model, tmp_path):
    from transformers import AutoModelForCausalLM

    from certiflight.train_sft import main

    data = tmp_path / "distill"
    data.mkdir()
    rows = _rows(24)
    (data / "train.jsonl").write_text("\n".join(json.dumps(r) for r in rows[:20]))
    (data / "val.jsonl").write_text("\n".join(json.dumps(r) for r in rows[20:]))
    out = tmp_path / "ckpt"
    main(["--model", str(tiny_model), "--data", str(data), "--out", str(out), "--max-steps", "3",
          "--batch-size", "2", "--grad-accum", "2", "--eval-every", "2", "--lora-r", "4", "--lora-alpha", "8"])
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["train_loss"] > 0 and "eval_loss" in metrics
    assert (out / "adapter" / "adapter_config.json").exists()
    merged = AutoModelForCausalLM.from_pretrained(out / "merged")
    assert not any("lora" in name for name, _ in merged.named_parameters())
    cfg = json.loads((out / "train_config.json").read_text())
    assert cfg["train_data"]["examples"] == 20 and cfg["end_token"] == "<|im_end|>"


def test_only_the_solution_is_learned(tiny_model, tmp_path):
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    from certiflight.train_sft import tokenize_rows

    tok = AutoTokenizer.from_pretrained(tiny_model)
    rows = _rows(2)
    kept, _ = tokenize_rows(tok, rows, 2048)
    trainer = SFTTrainer(
        model=AutoModelForCausalLM.from_pretrained(tiny_model),
        args=SFTConfig(output_dir=str(tmp_path), completion_only_loss=True, report_to="none", use_cpu=True,
                       max_length=2048),
        train_dataset=Dataset.from_list(kept), processing_class=tok,
        peft_config=LoraConfig(r=4, target_modules="all-linear", task_type="CAUSAL_LM"),
    )
    batch = trainer.data_collator([trainer.train_dataset[0]])
    learned = [i for i, label in zip(batch["input_ids"][0].tolist(), batch["labels"][0].tolist(), strict=True)
               if label != -100]
    assert tok.decode(learned) == rows[0]["messages"][-1]["content"] + "<|im_end|>"
