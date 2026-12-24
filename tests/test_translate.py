"""Translating text solutions into programs, and building the code data set from them."""

import json

import pytest

from certiflight import translate as tr
from certiflight.distill import build, clean_program
from certiflight.prompts import SYSTEM_CODE_SI

QUESTION = "A 1,200 kg body with E = 148 GPa moves at 5 m/s at 11900 m on an ISA day. Give the result in J."
GOOD = "m = 1200\nE = 148e9\nh = 11900\nT = T0 - 0.0065 * h if h < 11000 else 216.65\nV = 5\n" \
       'print(f"ANSWER: {0.5 * m * V**2 * T / E:.6g} J")'


def test_question_numbers():
    assert tr.question_numbers(QUESTION) == [5.0, 148.0, 1200.0, 11900.0]
    polar = "CD = CD0 + CL^2/(pi e AR) with CD0 = 0.02 and AR = 8; 1.4 times its 1-g stall speed"
    assert tr.question_numbers(polar) == [0.02, 1.4, 8.0]


def test_unused_inputs():
    # 7 % more altitude stays in the isothermal layer, half of it does not: the altitude counts as used
    assert tr.unused_inputs(QUESTION, GOOD) == []
    assert tr.unused_inputs(QUESTION, GOOD.replace("V = 5", "V = sqrt(25)")) == [5.0]
    assert tr.unused_inputs(QUESTION, GOOD.replace("0.5 * m", "600")) == [1200.0]
    assert tr.unused_inputs("Take 3 m.", "x = 3\nprint(1 / (x - 3.21), 'ANSWER')") == []  # an error is a change too
    assert tr.unused_inputs("Take 3 m.", "import os; os._exit(1)") == [3.0]


def test_clean_program():
    good = "Plan: x.\n```python\nprint(1)\n```"
    assert clean_program(good + "\nThis prints 1.") == good
    assert clean_program(good + "\n" + good) is None
    assert clean_program("```\nprint(1)\n```") is None


@pytest.fixture
def runs(tmp_path):
    """A text run on three questions (the last one unsolved) and a data folder without test questions."""
    run = tmp_path / "text"
    run.mkdir()
    (run / "config.json").write_text(json.dumps({"split": "train", "mode": "cot"}))

    def sample(text, error):
        return {"text": text, "finish_reason": "stop",
                "verify": {"correct": error < 0.01, "unit_as_requested": True, "unit_missing": False, "rel_error": error}}

    with (run / "results.jsonl").open("w") as f:
        for i in range(3):
            f.write(json.dumps({
                "id": f"train-{i}", "split": "train", "template": "t", "family": "f", "difficulty": 1,
                "unit_mode": "canonical", "tags": [], "question": f"Double {i + 4} m. Give the length in m.",
                "answer": {"value": 2.0 * (i + 4), "unit": "m", "rtol": 0.01},
                "samples": [sample("rough\nANSWER: 1 m", 0.009), sample("<think>long</think>best\nANSWER: 1 m", 0.5 if i == 2 else 0.001)]
                if i < 2 else [sample("wrong", 0.5)],
            }) + "\n")
    return run


def test_translate_and_build(runs, tmp_path):
    seen, items = tr.load_solutions([runs])
    assert seen == 3 and [(it["id"], it["solution"][:4]) for it in items] == [("train-0", "best"), ("train-1", "best")]

    asked = []

    def complete(messages, n):
        asked.append(messages)
        x = int(messages[1]["content"].split()[1])
        program = "Plan: double it.\n```python\nx = {}\nprint(f\"ANSWER: {{{}}} m\")\n```"
        return [(program.format(x, "2 * x"), "stop"), (program.format(x, 2 * x), "stop")], 20  # the second one copies

    out = tmp_path / "run"
    out.mkdir()
    (out / "config.json").write_text(json.dumps({"split": "train", "mode": "code_si", "tag": "translated"}))
    assert tr.translate(items, complete, out, concurrency=1, progress=False) == 0
    assert "best\nANSWER" in asked[0][1]["content"] and asked[0][0]["content"] == SYSTEM_CODE_SI
    records = [json.loads(x) for x in (out / "results.jsonl").read_text().splitlines()]
    assert [r["question"] for r in records] == [it["question"] for it in items]  # without the solution
    assert [s["unused_inputs"] for s in records[0]["samples"]] == [[], [4.0]]
    assert tr.translate(items, complete, out, progress=False) == 0 and len(asked) == 2  # nothing is asked twice

    stats = build([out], [tmp_path], tmp_path / "data", per_question=2, val_frac=0.0, mode="code_si")
    rows = [json.loads(x) for x in (tmp_path / "data" / "train.jsonl").read_text().splitlines()]
    assert len(rows) == 2 == stats["questions_with_verified_solution"]
    assert all(r["messages"][0]["content"] == SYSTEM_CODE_SI and "{2 * x}" in r["messages"][2]["content"] for r in rows)
    with pytest.raises(SystemExit, match="expected"):
        build([out], [tmp_path], tmp_path / "data")
