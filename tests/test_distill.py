import json

import pytest

from certiflight.distill import build, clean_solution, hard
from certiflight.generate import build as build_data
from certiflight.prompts import SYSTEM_COT


def _run(tmp_path, name, items, texts_for, split="train", tag="teacherA", finish="stop"):
    """Write a fake teacher run; texts_for(item) -> list of (text, correct)."""
    d = tmp_path / "runs" / name
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({"split": split, "mode": "cot", "tag": tag}))
    lines = []
    for it in items:
        samples = [
            {"text": t, "finish_reason": finish,
             "verify": {"correct": ok, "unit_as_requested": True, "unit_missing": False}}
            for t, ok in texts_for(it)
        ]
        lines.append(json.dumps({**{k: it[k] for k in ("id", "template", "family", "difficulty", "unit_mode")},
                                 "question": it["question"], "answer": it["answer"], "samples": samples}))
    (d / "results.jsonl").write_text("\n".join(lines))
    return d


@pytest.fixture
def data(tmp_path):
    d = tmp_path / "data"
    build_data(d, seed=5, sizes={"train": 60, "val": 10, "test_id": 20, "test_ood": 8}, mixed_prob=0.5)
    items = [json.loads(line) for line in (d / "train.jsonl").read_text().splitlines()]
    return d, items


def test_clean_solution():
    assert clean_solution("<think>long</think>\nStep 1\nANSWER: 3 km\nThanks!") == "Step 1\nANSWER: 3 km"
    assert clean_solution("no answer here") is None


def test_build_keeps_only_verified_and_reports_coverage(data, tmp_path):
    d, items = data

    def texts(it):
        n = int(it["id"].split("-")[1])
        if n % 3 == 0:  # unsolved
            return [("wrong\nANSWER: 1 m", False)] * 2
        return [("sol A\nANSWER: 1 m", True), ("sol  a\nANSWER: 1 m", True), ("sol B\nANSWER: 1 m\nbye", True)]

    run = _run(tmp_path, "a", items, texts)
    stats = build([run], d, tmp_path / "out", per_question=2, val_frac=0.0)
    rows = [json.loads(line) for line in (tmp_path / "out" / "train.jsonl").read_text().splitlines()]
    solved = sum(1 for it in items if int(it["id"].split("-")[1]) % 3)
    assert stats["questions_with_verified_solution"] == solved
    assert len(rows) == 2 * solved  # "sol A" and "sol  a" are the same after normalisation
    assert all(r["messages"][0]["content"] == SYSTEM_COT for r in rows)
    assert all(r["messages"][2]["content"].endswith("ANSWER: 1 m") for r in rows)  # trailing "bye" removed
    assert {r["source"] for r in rows} == {"teacherA"}


def test_truncated_samples_are_not_used(data, tmp_path):
    d, items = data
    run = _run(tmp_path, "t", items, lambda it: [("x\nANSWER: 1 m", True)], finish="length")
    assert build([run], d, tmp_path / "out")["questions_with_verified_solution"] == 0


def test_refuses_evaluation_splits_and_leaks(data, tmp_path):
    d, items = data
    run = _run(tmp_path, "bad", items, lambda it: [], split="test_id")
    with pytest.raises(SystemExit):
        build([run], d, tmp_path / "out")
    test_items = [json.loads(line) for line in (d / "test_id.jsonl").read_text().splitlines()]
    leak = _run(tmp_path, "leak", test_items[:3], lambda it: [], split="train")
    with pytest.raises(SystemExit, match="evaluation split"):
        build([leak], d, tmp_path / "out")


def test_hard_lists_unsolved_items(data, tmp_path):
    d, items = data
    run = _run(tmp_path, "a", items[:30], lambda it: [("x\nANSWER: 1 m", it["id"].endswith(("0", "2", "4")))])
    n = hard([run], d, tmp_path / "hard.jsonl")
    hard_items = [json.loads(line) for line in (tmp_path / "hard.jsonl").read_text().splitlines()]
    assert n == len(hard_items) == sum(1 for it in items[:30] if not it["id"].endswith(("0", "2", "4")))
    assert all("given" in it for it in hard_items)  # full generator items, usable by certiflight.eval


def test_unfinished_run_uses_partial_results(data, tmp_path):
    from certiflight.distill import load_run

    _, items = data
    d = _run(tmp_path, "b", items[:6], lambda it: [(f"work\nANSWER: {it['answer']['text']}", True)], tag="teacherB")
    lines = (d / "results.jsonl").read_text().splitlines()
    (d / "results.jsonl").unlink()
    (d / "results.partial.jsonl").write_text("\n".join(lines[:4]) + "\n" + lines[4][:30])
    _, records = load_run(d)
    assert [r["id"] for r in records] == [it["id"] for it in items[:4]]
