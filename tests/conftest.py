"""Shared fixtures: a tiny random Qwen3 model with a Qwen3-style tokenizer, built locally."""

import random
from pathlib import Path

import pytest

from certiflight.prompts import build_messages
from certiflight.templates import TRAIN_TEMPLATES, instantiate

SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]


def _qwen3_template() -> str:
    import trl

    return (Path(trl.__file__).parent / "chat_templates" / "qwen3.jinja").read_text()


def _conversation(i):
    tids = sorted(TRAIN_TEMPLATES)
    item = instantiate(TRAIN_TEMPLATES[tids[i % len(tids)]], random.Random(i), mixed_units=False)
    return build_messages(item, "cot") + [{"role": "assistant", "content": f"ANSWER: {item['answer']['text']}"}]


@pytest.fixture(scope="session")
def tiny_model(tmp_path_factory):
    pytest.importorskip("trl")
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    d = tmp_path_factory.mktemp("tiny-qwen3")
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    corpus = [m["content"] for i in range(40) for m in _conversation(i)]
    tok.train_from_iterator(corpus, trainers.BpeTrainer(
        vocab_size=600, special_tokens=SPECIAL, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|endoftext|>")
    fast.chat_template = _qwen3_template()
    fast.save_pretrained(d)
    cfg = Qwen3Config(vocab_size=len(fast), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=4096,
                      tie_word_embeddings=True, eos_token_id=fast.eos_token_id, pad_token_id=fast.pad_token_id)
    Qwen3ForCausalLM(cfg).save_pretrained(d)
    return d
