import json

import pytest

from certiflight.quantize import calibration_rows


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _sample(i, step, reason="ok", split="train"):
    return {"id": f"{split}-{i}", "step": step, "reason": reason, "text": f"solution {i} at {step}"}


def test_calibration_uses_late_correct_training_samples(tmp_path):
    samples = _write(tmp_path / "s.jsonl", [_sample(1, 5), _sample(2, 95), _sample(2, 99), _sample(3, 99, "wrong_value")])
    train = _write(tmp_path / "t.jsonl", [{"id": f"train-{i}", "question": f"q{i}"} for i in range(5)])
    assert calibration_rows(samples, train, n=10, last_steps=10) == [{"question": "q2", "solution": "solution 2 at 99"}]


def test_calibration_refuses_evaluation_questions(tmp_path):
    samples = _write(tmp_path / "s.jsonl", [_sample(1, 5, split="test_id")])
    with pytest.raises(ValueError, match="training questions"):
        calibration_rows(samples, _write(tmp_path / "t.jsonl", []), n=10)
