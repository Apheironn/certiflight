import json

from certiflight.generate import build
from certiflight.templates import HELDOUT_TEMPLATES, TRAIN_TEMPLATES

SIZES = {"train": 300, "val": 50, "test_id": 100, "test_ood": 40}


def _load(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_build_is_deterministic_and_leak_free(tmp_path):
    m1 = build(tmp_path / "a", seed=7, sizes=SIZES, mixed_prob=0.5)
    m2 = build(tmp_path / "b", seed=7, sizes=SIZES, mixed_prob=0.5)
    for split in SIZES:
        assert m1["splits"][split]["sha256"] == m2["splits"][split]["sha256"]
        assert m1["splits"][split]["n"] == SIZES[split]

    splits = {s: _load(tmp_path / "a" / f"{s}.jsonl") for s in SIZES}
    questions = [it["question"] for items in splits.values() for it in items]
    assert len(questions) == len(set(questions)), "duplicate question across or within splits"

    assert {it["template"] for it in splits["test_ood"]} <= set(HELDOUT_TEMPLATES)
    for s in ("train", "val", "test_id"):
        assert {it["template"] for it in splits[s]} <= set(TRAIN_TEMPLATES)
    # round-robin: every training template is represented in test_id
    assert {it["template"] for it in splits["test_id"]} == set(TRAIN_TEMPLATES)


def test_test_sets_do_not_depend_on_train_size(tmp_path):
    small = build(tmp_path / "s", seed=1, sizes=SIZES, mixed_prob=0.5)
    big = build(tmp_path / "b", seed=1, sizes={**SIZES, "train": 900}, mixed_prob=0.5)
    for split in ("test_ood", "test_id", "val"):
        assert small["splits"][split]["sha256"] == big["splits"][split]["sha256"]


def test_different_seed_changes_data(tmp_path):
    a = build(tmp_path / "a", seed=1, sizes=SIZES, mixed_prob=0.5)
    b = build(tmp_path / "b", seed=2, sizes=SIZES, mixed_prob=0.5)
    assert a["splits"]["test_id"]["sha256"] != b["splits"]["test_id"]["sha256"]
