"""GRPO: the reward, the rollout client and a tiny CPU run against a fake vLLM server."""

import argparse
import json
import random
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from certiflight.reward import score
from certiflight.templates import TRAIN_TEMPLATES, instantiate
from certiflight.train_grpo import PolicyServer, blend, load_questions, mix, parse_mix


def _items(n, split="train"):
    tids = sorted(TRAIN_TEMPLATES)
    items = []
    for i in range(n):
        item = instantiate(TRAIN_TEMPLATES[tids[i % len(tids)]], random.Random(i), mixed_units=False)
        items.append({**item, "id": f"{split}-{i}", "split": split})
    return items


ITEM = {"answer": {"value": 10.0, "unit": "km", "rtol": 0.01}}


@pytest.mark.parametrize("text, reward", [
    ("ANSWER: 10 km", 1.0),
    ("ANSWER: 10000 m", 1.0),
    ("ANSWER: 10", 0.9),
    ("ANSWER: 12 km", 0.0),
    ("ANSWER: 12", -0.1),
    ("ANSWER: 10 kg", 0.0),
    ("ANSWER: 10 <unit>", -0.2),
    ("The result is 10 km.", -0.2),
    ("<think>ANSWER: 10 km</think>no answer", -0.2),
    ("ANSWER: 10 km\nANSWER: 12 km", 0.0),  # only the last line counts, so listing guesses does not pay
])
def test_reward(text, reward):
    assert score(text, ITEM)[0] == pytest.approx(reward)


def test_evaluation_splits_are_refused(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text("\n".join(json.dumps(it) for it in _items(3) + _items(1, "val")))
    with pytest.raises(SystemExit, match="never train on it"):
        load_questions(path)
    path.write_text("\n".join(json.dumps(it) for it in _items(5)))
    assert [it["id"] for it in load_questions(path, skip=1, limit=2)] == ["train-1", "train-2"]


def test_mix():
    single, composed = _items(30), _items(10, "train_comp")
    items = mix(single, composed, 0.5, seed=0)
    assert len(items) == 20 == len({it["id"] for it in items})
    assert sum(it["split"] == "train_comp" for it in items) == 10
    assert items == mix(single, composed, 0.5, seed=0) != mix(single, composed, 0.5, seed=1)
    assert len(mix(single, composed, 0.25, seed=0)) == 40
    with pytest.raises(SystemExit):
        mix(single, composed, 1.0, seed=0)


class FakeVLLM(BaseHTTPRequestHandler):
    """Loads adapters by name and answers with random tokens, as the real server would in shape."""

    def log_message(self, *args):
        pass

    def do_POST(self):
        s = self.server
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        s.requests.append((self.path, body))
        status, out = 200, {}
        if self.path == "/v1/load_lora_adapter":
            s.loaded[body["lora_name"]] = (Path(body["lora_path"]) / "adapter_config.json").exists()
        elif self.path == "/v1/unload_lora_adapter":
            del s.loaded[body["lora_name"]]
        elif body["model"] not in s.loaded:
            status, out = 404, {"error": "unknown model"}
        elif self.path == "/v1/completions":
            choices = []
            for i in range(body["n"]):
                ids = [random.randrange(5, 500) for _ in range(random.randrange(3, 12))] + body["stop_token_ids"]
                choices.append({"index": i, "token_ids": ids, "logprobs": {"token_logprobs": [-6.0] * len(ids)}})
            out = {"choices": choices[::-1]}
        else:
            out = {"choices": [{"index": 0, "message": {"content": "ANSWER: 1 m"}, "finish_reason": "stop"}]}
        data = json.dumps(out).encode()
        self.send_response(status)
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def fake_server():
    s = ThreadingHTTPServer(("127.0.0.1", 0), FakeVLLM)
    s.requests, s.loaded = [], {}
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield s
    s.shutdown()


def _url(server):
    return f"http://127.0.0.1:{server.server_port}"


def test_blend():
    parts = [([{"id": f"{name}{i}"} for i in range(n)], share) for name, n, share in (("a", 100, 0.5), ("b", 30, 0.3), ("c", 40, 0.2))]
    items = blend(parts, seed=0)
    assert Counter(i["id"][0] for i in items) == {"a": 50, "b": 30, "c": 20}
    assert len({i["id"] for i in items}) == 100 and items == blend(parts, seed=0)
    with pytest.raises(SystemExit):
        blend(parts[:2], seed=0)
    assert parse_mix("d/v2/new.jsonl:4000=0.5") == (Path("d/v2/new.jsonl"), 4000, 0.5)
    assert parse_mix("C:/x/new.jsonl=0.25") == (Path("C:/x/new.jsonl"), 0, 0.25)
    with pytest.raises(argparse.ArgumentTypeError):
        parse_mix("new.jsonl")


def test_policy_server(fake_server, tmp_path):
    def save(path):
        Path(path).mkdir(parents=True)
        (Path(path) / "adapter_config.json").write_text("{}")

    policy = PolicyServer(_url(fake_server), tmp_path)
    policy.sync(0, save)
    policy.sync(0, save)  # nothing to do: the server has this step already
    policy.sync(1, save)
    assert fake_server.loaded == {"policy-1": True}
    assert [p.name for p in tmp_path.iterdir()] == ["step-1"]

    ids, logprobs = policy.generate([[1, 2], [1, 2], [3]], max_tokens=20, temperature=1.0, stop_token_ids=[2])
    sent = [body for path, body in fake_server.requests if path == "/v1/completions"]
    assert sorted((b["prompt"], b["n"]) for b in sent) == [([1, 2], 2), ([3], 1)]
    assert len(ids) == 3 and all(len(i) == len(lp) and i[-1] == 2 for i, lp in zip(ids, logprobs, strict=True))

    policy.name = "gone"
    with pytest.raises(RuntimeError, match="HTTP 404"):
        policy.generate([[1]], max_tokens=20, temperature=1.0, stop_token_ids=[2])


@pytest.mark.parametrize("composed", ["", "composed", "mix"])
def test_training_end_to_end(tiny_model, fake_server, tmp_path, monkeypatch, composed):
    pytest.importorskip("trl")
    from certiflight import train_grpo

    # Random tokens are never correct; rewards that differ within a group are needed to get a gradient.
    real = train_grpo.score
    monkeypatch.setattr(train_grpo, "score", lambda text, item, mode: (float(len(text) % 2), real(text, item)[1]))
    data = tmp_path / "data"
    data.mkdir()
    (data / "train.jsonl").write_text("\n".join(json.dumps(it) for it in _items(12)))
    (data / "val.jsonl").write_text("\n".join(json.dumps(it) for it in _items(4, "val")))
    out = tmp_path / "grpo"
    argv = ["--model", str(tiny_model), "--out", str(out), "--data", str(data), "--base-url", _url(fake_server),
            "--skip", "2", "--max-steps", "2", "--prompts-per-step", "2", "--group-size", "4", "--batch-size", "4",
            "--max-tokens", "16", "--lora-r", "4", "--lora-alpha", "8", "--eval-every", "2", "--eval-limit", "4"]
    if composed == "composed":
        (data / "train_comp.jsonl").write_text("\n".join(json.dumps(it) for it in _items(12, "train_comp")))
        (data / "val_comp.jsonl").write_text("\n".join(json.dumps(it) for it in _items(4, "val_comp")))
        argv += ["--composed", str(data)]
    if composed == "mix":  # half of the questions lack an input
        lost = [{**it, "question": "Incomplete: " + it["question"], "answer": {"value": None, "unit": "m", "unsolvable": True}} for it in _items(12, "train_missing")]
        (data / "lost.jsonl").write_text("\n".join(json.dumps(it) for it in lost))
        (data / "val_hard.jsonl").write_text("\n".join(json.dumps(it) for it in _items(4, "val_hard")))
        argv += ["--mix", f"{data / 'lost.jsonl'}:2=0.5", "--check", str(data / "val_hard.jsonl")]
    train_grpo.main(argv)

    metrics = json.loads((out / "metrics.json").read_text())
    steps = [h for h in metrics["log_history"] if "reward/correct" in h]
    assert metrics["steps"] == len(steps) == 2
    assert all(h["grad_norm"] > 0 and "sampling/logprob_gap" in h for h in steps)
    samples = [json.loads(line) for line in (out / "samples.jsonl").read_text().splitlines()]
    assert len(samples) == 2 * 2 * 4
    assert not {"train-0", "train-1"} & {s["id"] for s in samples}  # --skip
    checks = [json.loads(line) for line in (out / "val.jsonl").read_text().splitlines()]
    sets = {"": ["val"], "composed": ["val", "val_comp"], "mix": ["val_hard"]}[composed]
    if composed == "mix":
        assert {s["id"].rsplit("-", 1)[0] for s in samples} <= {"train", "train_missing"}
        assert not {"train_missing-0", "train_missing-1"} & {s["id"] for s in samples}
        assert all(c["refused_solvable"] == 0 for c in checks)
    assert [(c["step"], c["set"]) for c in checks] == [(step, name) for step in (0, 2) for name in sets]
    assert (out / "merged" / "config.json").exists() and (out / "adapter" / "adapter_config.json").exists()
    # each step generated with its own adapter version
    used = [b["model"] for p, b in fake_server.requests if p == "/v1/completions"]
    assert used == ["policy-0"] * 2 + ["policy-1"] * 2

    with pytest.raises(SystemExit):  # never overwrite a run by accident
        train_grpo.main(argv)
