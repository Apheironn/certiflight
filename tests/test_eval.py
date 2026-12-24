import json
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from certiflight.eval import evaluate, main
from certiflight.generate import build
from certiflight.metrics import bootstrap_ci, pass_at_k
from certiflight.report import table
from certiflight.sandbox import extract_code, run_code, strip_thinking
from certiflight.templates import TRAIN_TEMPLATES, instantiate
from certiflight.units import fmt_sig

FROZEN_PROMPT_DIGEST = "a9bcb420a20fc682"  # prompt version p2
FROZEN_CODE_PROMPT_DIGEST = "fa0dfcca4dd08f9b"  # prompt version p4


def _items(n=12):
    tids = sorted(TRAIN_TEMPLATES)
    return [
        {"id": f"t-{i}", "split": "test_id", "tags": [],
         **instantiate(TRAIN_TEMPLATES[tids[i % len(tids)]], random.Random(i), mixed_units=i % 2 == 0)}
        for i in range(n)
    ]


def _answer_line(item, factor=1.0):
    a = item["answer"]
    unit = "" if a["unit"] == "dimensionless" else a["unit_display"]
    return f"ANSWER: {fmt_sig(a['value'] * factor, 6)} {unit}".rstrip()


def _client_for(items, make_text):
    by_question = {it["question"]: it for it in items}

    def complete(messages, n):
        item = by_question[messages[-1]["content"]]
        return [(make_text(item, k), "stop") for k in range(n)], 10 * n

    return complete


def test_cot_perfect_and_wrong():
    items = _items()
    recs, stats = evaluate(items, _client_for(items, lambda it, k: "<think>x</think>Steps...\n" + _answer_line(it)),
                           "cot", progress=False)
    assert all(r["samples"][0]["verify"]["correct"] for r in recs)
    assert stats["tokens_per_sample"] == 10
    recs, _ = evaluate(items, _client_for(items, lambda it, k: _answer_line(it, 1.2)), "cot", progress=False)
    assert not any(r["samples"][0]["verify"]["correct"] for r in recs)


def test_pot_runs_code_and_counts_errors():
    items = _items(6)

    def code(it, k):
        if k == 0:
            return f"Here:\n```python\nimport pint\nureg = pint.UnitRegistry()\nprint({_answer_line(it)!r})\n```"
        if k == 1:
            return "```python\nraise ValueError('boom')\n```"
        return "no code, sorry"

    recs, _ = evaluate(items, _client_for(items, code), "pot", n=3, progress=False)
    from certiflight.metrics import compute_summary

    s = compute_summary(recs)
    assert s["acc_first_sample"]["acc"] == 1.0
    assert s["pass_at_k"]["3"] == 1.0
    assert s["pot"]["runtime_error"] == pytest.approx(1 / 3)
    assert s["pot"]["no_code_block"] == pytest.approx(1 / 3)


def test_sandbox_guards():
    assert run_code("print('ANSWER: 1 m')").stdout.strip() == "ANSWER: 1 m"
    assert "halted" in run_code("import socket").stderr
    assert run_code("while True: pass", timeout=1).timed_out
    assert extract_code("a\n```python\nx=1\n```\nb\n```py\ny=2\n```") == "y=2\n"
    assert extract_code("```python\nx=1\n```<think>") == "x=1\n"
    assert strip_thinking("<think>ANSWER: 1</think>ANSWER: 2") == "ANSWER: 2"
    # Seen in the Qwen3-1.7B baseline: an untagged "expected output" block after the program.
    text = 'Code:\n```python\nprint(f"ANSWER: {1.5:.4g} mm")\n```\n\n**Output:**\n```\nANSWER: 12.3456 mm\n```'
    assert extract_code(text) == 'print(f"ANSWER: {1.5:.4g} mm")\n'
    assert run_code(extract_code(text)).stdout.strip() == "ANSWER: 1.5 mm"
    assert extract_code("```\nx = 1\nprint(x)\n```") == "x = 1\nprint(x)\n"  # untagged but valid code
    assert extract_code("```\nANSWER: 3 mm\n```") is None  # untagged and not code


def test_metrics():
    assert pass_at_k(8, 0, 1) == 0
    assert pass_at_k(8, 8, 4) == 1
    assert pass_at_k(4, 1, 1) == pytest.approx(0.25)
    lo, hi = bootstrap_ci([1.0] * 50 + [0.0] * 50)
    assert 0.38 < lo < 0.5 < hi < 0.62


class _FakeOpenAI(BaseHTTPRequestHandler):
    answers: dict = {}

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        q = body["messages"][-1]["content"]
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        payload = {
            "choices": [{"index": 0, "message": {"content": "work\n" + self.answers[q]}, "finish_reason": "stop"}],
            "usage": {"completion_tokens": 7},
        }
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def test_cli_end_to_end(tmp_path):
    data = tmp_path / "data"
    build(data, seed=3, sizes={"train": 30, "val": 10, "test_id": 30, "test_ood": 8}, mixed_prob=0.5)
    items = [json.loads(line) for line in (data / "test_id.jsonl").read_text(encoding="utf-8").splitlines()]
    _FakeOpenAI.answers = {it["question"]: _answer_line(it) for it in items}
    server = HTTPServer(("127.0.0.1", 0), _FakeOpenAI)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        main(["--model", "fake/model-1b", "--data", str(data), "--limit", "20", "--no-think", "--concurrency", "4",
              "--base-url", f"http://127.0.0.1:{server.server_port}/v1", "--out", str(tmp_path / "runs")])
    finally:
        server.shutdown()
    (run_dir,) = (tmp_path / "runs").iterdir()
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["acc_first_sample"]["acc"] == 1.0 and summary["n_items"] == 20
    assert json.loads((run_dir / "config.json").read_text(encoding="utf-8"))["data_sha256"]
    assert "Accuracy: 100.0 %" in (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "model-1b" in table([run_dir])


def test_regrade_rewrites_summary(tmp_path):
    from certiflight.eval import summary_markdown
    from certiflight.metrics import compute_summary
    from certiflight.regrade import regrade_run

    items = _items(4)
    recs, stats = evaluate(items, _client_for(items, lambda it, k: "### Final Answer:\n" + _answer_line(it)),
                           "cot", progress=False)
    for r in recs:  # pretend an older verifier failed every sample
        for s in r["samples"]:
            s["verify"] = {**s["verify"], "correct": False, "reason": "bad_number"}
    run = tmp_path / "run"
    run.mkdir()
    cfg = {"model": "m", "mode": "cot", "split": "test_id", "temperature": 0, "max_tokens": 10}
    summary = {**compute_summary(recs), "stats": stats}
    (run / "config.json").write_text(json.dumps(cfg))
    (run / "summary.json").write_text(json.dumps(summary))
    (run / "summary.md").write_text(summary_markdown(cfg, summary))
    (run / "results.jsonl").write_text("\n".join(json.dumps(r) for r in recs))
    assert regrade_run(run) == (0.0, 1.0)


def test_frozen_prompts_unchanged():
    import hashlib

    from certiflight.prompts import SYSTEM_CODE_SI, SYSTEM_COT, SYSTEM_POT

    # If this fails, a frozen prompt was edited. Restore it; prompts are frozen since stage 1 (p2).
    digest = hashlib.sha256((SYSTEM_COT + "\0" + SYSTEM_POT).encode()).hexdigest()[:16]
    assert digest == FROZEN_PROMPT_DIGEST, digest
    digest = hashlib.sha256(SYSTEM_CODE_SI.encode()).hexdigest()[:16]
    assert digest == FROZEN_CODE_PROMPT_DIGEST, digest


def test_pint_snippets_run_in_sandbox():
    code = (
        "import math, pint\nureg = pint.UnitRegistry()\n"
        "t = ureg('2.5 in'); v = 1 * ureg.knot; c = ureg('0.6 lb/(lbf*h)')\n"
        "print(f\"ANSWER: {t.to('mm').magnitude:.4g} mm {math.cos((30 * ureg.deg).to('rad').magnitude):.3f}\")"
    )
    assert run_code(code).stdout.startswith("ANSWER: 63.5 mm 0.866")


def test_failed_requests_are_recorded_not_fatal():
    from certiflight.eval import AbortRun

    items = _items(10)
    bad = {it["question"] for it in items[:3]}
    good = _client_for(items, lambda it, k: _answer_line(it))

    def flaky(messages, n):
        if messages[-1]["content"] in bad:
            raise RuntimeError("HTTP 400: nope")
        return good(messages, n)

    seen = []
    recs, stats = evaluate(items, flaky, "cot", n=2, progress=False, on_record=seen.append)
    assert stats["failed_items"] == 3 and len(recs) == 10 and len(seen) == 7
    failed = [r for r in recs if r["question"] in bad]
    assert all(s["finish_reason"] == "error" and s["verify"]["reason"] == "request_error" and "nope" in s["error"]
               for r in failed for s in r["samples"])
    assert sum(r["samples"][0]["verify"]["correct"] for r in recs) == 7

    def down(messages, n):
        raise RuntimeError("connection refused")

    with pytest.raises(AbortRun, match="connection refused"):
        evaluate(items, down, "cot", concurrency=2, progress=False)


class _SlowServer(BaseHTTPRequestHandler):
    calls = 0

    def do_POST(self):  # noqa: N802
        type(self).calls += 1
        self.rfile.read(int(self.headers["Content-Length"]))
        time.sleep(1.0)
        try:
            self.send_response(200)
            self.end_headers()
        except OSError:
            pass

    def log_message(self, *args):
        pass


def test_client_does_not_retry_a_timeout():
    from certiflight.eval import make_openai_client

    server = HTTPServer(("127.0.0.1", 0), _SlowServer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        complete = make_openai_client(f"http://127.0.0.1:{server.server_port}/v1", "m", 0.0, 1.0, 10, {}, None,
                                      timeout=0.2)
        t0 = time.perf_counter()
        with pytest.raises(RuntimeError, match="no response within"):
            complete([{"role": "user", "content": "q"}], 1)
        assert time.perf_counter() - t0 < 1.0 and _SlowServer.calls == 1
    finally:
        server.shutdown()


class _FlakyOpenAI(_FakeOpenAI):
    reject: set = set()
    seen: list = []

    def do_POST(self):  # noqa: N802
        length = int(self.headers["Content-Length"])
        body = json.loads(self.rfile.read(length))
        q = body["messages"][-1]["content"]
        type(self).seen.append(q)
        if q in self.reject:
            msg = b'{"error": "max_tokens is too large"}'
            self.send_response(400)
            self.send_header("Content-Length", str(len(msg)))
            self.end_headers()
            self.wfile.write(msg)
            return
        payload = {"choices": [{"index": 0, "message": {"content": "work\n" + self.answers[q]},
                                "finish_reason": "stop"}], "usage": {"completion_tokens": 7}}
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def test_cli_resume_retries_failures_and_continues_partial_runs(tmp_path):
    data = tmp_path / "data"
    build(data, seed=4, sizes={"train": 30, "val": 10, "test_id": 30, "test_ood": 8}, mixed_prob=0.5)
    items = [json.loads(line) for line in (data / "test_id.jsonl").read_text(encoding="utf-8").splitlines()][:20]
    _FlakyOpenAI.answers = {it["question"]: _answer_line(it) for it in items}
    _FlakyOpenAI.reject = {it["question"] for it in items[:4]}
    _FlakyOpenAI.seen = []
    server = HTTPServer(("127.0.0.1", 0), _FlakyOpenAI)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/v1"
    try:
        main(["--model", "fake/m", "--data", str(data), "--limit", "20", "--no-think", "--concurrency", "4",
              "--base-url", url, "--out", str(tmp_path / "runs"), "--tag", "flaky"])
        (run_dir,) = (tmp_path / "runs").iterdir()
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        assert summary["acc_first_sample"]["acc"] == 0.8 and summary["stats"]["failed_items"] == 4
        assert summary["failure_reasons"]["request_error"] == 0.2
        assert not (run_dir / "results.partial.jsonl").exists()

        # --resume sends only the failed items again, with the run's own settings
        _FlakyOpenAI.reject, _FlakyOpenAI.seen = set(), []
        main(["--resume", str(run_dir), "--base-url", url])
        assert sorted(_FlakyOpenAI.seen) == sorted(it["question"] for it in items[:4])
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        assert summary["acc_first_sample"]["acc"] == 1.0 and summary["n_items"] == 20
        ids = [json.loads(line)["id"] for line in (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()]
        assert ids == [it["id"] for it in items]

        # a run stopped half way has only results.partial.jsonl (last line possibly cut off)
        lines = (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
        (run_dir / "results.jsonl").unlink()
        (run_dir / "results.partial.jsonl").write_text("\n".join(lines[:5]) + "\n" + lines[5][:40])
        _FlakyOpenAI.seen = []
        main(["--resume", str(run_dir), "--base-url", url])
        assert len(_FlakyOpenAI.seen) == 15
        assert json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))["acc_first_sample"]["acc"] == 1.0
        assert json.loads((run_dir / "config.json").read_text(encoding="utf-8"))["tag"] == "flaky"
    finally:
        server.shutdown()
