import json
import random

import pytest

from certiflight.paired import compare, main, question_scores, sign_flip_p


def write_run(path, scores):
    path.mkdir()
    rows = [{"id": k, "family": "a", "samples": [{"verify": {"correct": c}} for c in v]} for k, v in scores.items()]
    (path / "results.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return path


def test_scores_and_table(tmp_path, capsys):
    a = write_run(tmp_path / "a", {f"q{i}": [False, False] for i in range(20)})
    b = write_run(tmp_path / "b", {f"q{i}": [True, i % 2 == 0] for i in range(20)})
    assert question_scores(b)[0]["q1"] == 0.5
    main([str(a), str(b), "--by", "family"])
    out = capsys.readouterr().out
    assert "+75.0" in out and "a 75.0 (n=20)" in out


def test_p_value():
    rng = random.Random(0)
    assert sign_flip_p([0.0] * 50) == 1.0
    assert sign_flip_p([0.25] * 30) < 0.01
    assert sign_flip_p([rng.choice((-1.0, 1.0)) for _ in range(100)]) > 0.05


def test_different_questions_are_refused():
    with pytest.raises(SystemExit):
        compare({"a": 1.0}, {"b": 1.0})
