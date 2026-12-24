import json

import pytest

from certiflight.dataset_v2 import SIZES, build
from certiflight.eval import grade_sample
from certiflight.taught import build as build_taught
from certiflight.taught import check_all, example


def _rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_build(tmp_path):
    data, keep = tmp_path / "data" / "v2", tmp_path / "keep"
    build(data, 0, {**dict.fromkeys(SIZES, 20), "train_new": 60, "train_missing": 20})
    keep.mkdir()
    old = {"id": "old", "source": "teacher", "messages": [{"role": "user", "content": "q"}]}
    (keep / "train.jsonl").write_text((json.dumps(old) + "\n") * 30)
    stats = build_taught(data, keep, tmp_path / "out", new=40, missing=10, old=20)
    assert stats["kinds"] == {"worked": 40, "refusal": 10, "older code data": 20}
    none = build_taught(data, keep, tmp_path / "none", new=5, missing=0, old=3)
    assert none["kinds"] == {"worked": 5, "older code data": 3}
    rows = _rows(tmp_path / "out" / "train.jsonl") + _rows(tmp_path / "out" / "val.jsonl")
    assert len(rows) == 70
    items = {i["id"]: i for s in ("train_new", "train_missing") for i in _rows(data / f"{s}.jsonl")}
    for r in rows:
        if r["id"] in items:
            assert grade_sample(r["messages"][2]["content"], "stop", items[r["id"]], "code_si", 10.0)["verify"]["correct"]
            assert r["messages"][1]["content"] == items[r["id"]]["question"]


def test_wrong_reference_stops_the_build(tmp_path):
    build(tmp_path / "v2", 0, {**dict.fromkeys(SIZES, 2), "train_new": 4, "train_missing": 4})
    items = _rows(tmp_path / "v2" / "train_new.jsonl")
    assert example(items[0], "worked")["messages"][0]["role"] == "system"
    items[1]["answer"]["value"] *= 1.2
    with pytest.raises(SystemExit, match="1 worked examples are wrong"):
        check_all(items)
