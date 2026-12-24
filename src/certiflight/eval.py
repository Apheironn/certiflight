"""Evaluate a model served behind an OpenAI-compatible API (vLLM, llama.cpp, LM Studio, a cloud API).

    vllm serve Qwen/Qwen3-1.7B --max-model-len 4096 --generation-config vllm
    python -m certiflight.eval --model Qwen/Qwen3-1.7B --mode cot --split test_id --limit 200 --no-think

Writes runs/<timestamp>_<model>_<mode>_<split>/ with
  config.json            arguments, git commit, data manifest hash (written at the start)
  results.partial.jsonl  every finished item, appended as it finishes (removed at the end)
  results.jsonl          one line per item: every sample, graded
  summary.json           accuracy with 95 % bootstrap CIs and breakdowns
  summary.md             the same, readable

A long run that was stopped (Ctrl+C, a crash, the machine went to sleep) continues where it stopped:

    python -m certiflight.eval --resume runs/<run folder>

Items whose request failed are recorded as wrong (reason request_error) and are retried by --resume.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime
from pathlib import Path
from typing import Any

from . import __version__
from .metrics import compute_summary
from .prompts import CODE_MODES, SYSTEMS, build_messages
from .sandbox import extract_code, run_code, strip_thinking
from .verify import check

# A completion function takes (messages, n) and returns (list of (text, finish_reason), completion_tokens).
CompleteFn = Callable[[list[dict[str, str]], int], tuple[list[tuple[str, str]], int]]


def make_openai_client(
    base_url: str,
    model: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    extra_body: dict[str, Any],
    api_key: str | None,
    timeout: float = 3600.0,
    retries: int = 3,
) -> CompleteFn:
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    def complete(messages: list[dict[str, str]], n: int) -> tuple[list[tuple[str, str]], int]:
        body = {
            "model": model,
            "messages": messages,
            "n": n,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            **extra_body,
        }
        data = json.dumps(body).encode()
        for attempt in range(retries + 1):
            try:
                req = urllib.request.Request(url, data=data, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    payload = json.loads(resp.read())
                choices = sorted(payload["choices"], key=lambda c: c.get("index", 0))
                texts = [((c["message"].get("content") or ""), c.get("finish_reason") or "") for c in choices]
                return texts, int(payload.get("usage", {}).get("completion_tokens", 0))
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", "replace")[:300]
                if e.code < 500 or attempt == retries:  # a bad request does not get better by sending it again
                    raise RuntimeError(f"HTTP {e.code}: {detail}") from e
            except TimeoutError as e:
                # The server spent `timeout` seconds on this request and has dropped it; sending it again
                # would only waste the same time. Raise --timeout or lower --concurrency instead.
                raise RuntimeError(f"no response within {timeout:.0f} s") from e
            except (urllib.error.URLError, ConnectionError, json.JSONDecodeError) as e:
                if attempt == retries:
                    raise RuntimeError(f"request failed after {retries + 1} attempts: {e}") from e
            time.sleep(2**attempt)
        raise AssertionError("unreachable")

    return complete


def grade_sample(text: str, finish_reason: str, item: dict[str, Any], mode: str, exec_timeout: float) -> dict[str, Any]:
    sample: dict[str, Any] = {"text": text, "finish_reason": finish_reason}
    graded_text = strip_thinking(text)
    if mode in CODE_MODES:
        code = extract_code(text)
        if code is None:
            sample["exec"] = None
            if mode != "pot":  # pot (p2) falls back to an ANSWER line in the text; code_si needs a program
                graded_text = ""
        else:
            res = run_code(code, timeout=exec_timeout, mode=mode)
            sample["exec"] = res.to_dict()
            graded_text = res.stdout
    sample["verify"] = check(graded_text, item).to_dict()
    return sample


class AbortRun(RuntimeError):
    """Every request so far has failed: the server is down, overloaded or rejects the requests."""


def _fmt_duration(seconds: float) -> str:
    m = int(seconds // 60)
    return f"{m // 60}h{m % 60:02d}m" if m >= 60 else f"{m}m{int(seconds % 60):02d}s"


def evaluate(
    items: list[dict[str, Any]],
    complete: CompleteFn,
    mode: str,
    n: int = 1,
    concurrency: int = 32,
    use_system: bool = True,
    exec_timeout: float = 10.0,
    progress: bool = True,
    on_record: Callable[[dict[str, Any]], None] | None = None,
    heartbeat: float = 60.0,
    abort_after: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Query, grade and collect every item.

    on_record is called (in the main thread) with each item whose request succeeded, as it finishes.
    A failed request does not stop the run: its samples are empty, finish_reason "error", reason request_error.
    If the first `abort_after` finished items all failed, AbortRun is raised.
    A progress line is printed every few items and at least every `heartbeat` seconds.
    """
    records: list[dict[str, Any] | None] = [None] * len(items)
    total_tokens = 0
    failed = 0
    last_error = ""
    t0 = time.perf_counter()
    if abort_after is None:
        abort_after = max(5, min(concurrency, 32))

    def work(idx: int) -> tuple[int, dict[str, Any], int, str | None]:
        item = items[idx]
        error = None
        try:
            outputs, tokens = complete(build_messages(item, mode, use_system), n)
        except Exception as e:  # recorded and counted, never fatal for the run
            outputs, tokens, error = [("", "error")] * n, 0, f"{type(e).__name__}: {e}"
        samples = [grade_sample(text, fr, item, mode, exec_timeout) for text, fr in outputs]
        if error:
            for s in samples:
                s["error"] = error
                s["verify"] = {**s["verify"], "correct": False, "reason": "request_error"}
        rec = {k: item[k] for k in ("id", "split", "template", "family", "difficulty", "unit_mode", "tags")}
        rec["question"] = item["question"]
        rec["answer"] = item["answer"]
        rec["samples"] = samples
        rec["completion_tokens"] = tokens
        return idx, rec, tokens, error

    def report(done: int, now: float) -> None:
        elapsed = now - t0
        acc = sum(r["samples"][0]["verify"]["correct"] for r in records if r) / max(1, done)
        eta = elapsed / done * (len(items) - done) if done else float("nan")
        line = (f"  {done}/{len(items)} done  acc so far {acc:.3f}  {total_tokens / elapsed:.0f} tok/s  "
                f"elapsed {_fmt_duration(elapsed)}")
        if done:
            line += f"  eta {_fmt_duration(eta)}"
        else:
            line += f"  (waiting for the first answer; {min(concurrency, len(items))} requests in flight)"
        if failed:
            line += f"  failed {failed}"
        print(line, file=sys.stderr, flush=True)

    every = max(1, min(50, len(items) // 20))
    done = 0
    last_print = t0
    pool = ThreadPoolExecutor(max_workers=concurrency)
    pending = {pool.submit(work, i) for i in range(len(items))}
    try:
        while pending:
            finished, pending = wait(pending, timeout=heartbeat, return_when=FIRST_COMPLETED)
            before = done
            for fut in finished:
                idx, rec, tokens, error = fut.result()
                records[idx] = rec
                total_tokens += tokens
                done += 1
                if error:
                    failed += 1
                    last_error = error
                    if progress and (failed <= 3 or failed % 25 == 0):
                        print(f"  request failed for {rec['id']}: {error}", file=sys.stderr, flush=True)
                elif on_record is not None:
                    on_record(rec)
            if failed == done >= abort_after:
                raise AbortRun(f"the first {failed} requests all failed; last error: {last_error}")
            now = time.perf_counter()
            if progress and (done // every > before // every or now - last_print >= heartbeat or not pending):
                report(done, now)
                last_print = now
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown(wait=True)

    wall = time.perf_counter() - t0
    stats = {
        "wall_seconds": wall,
        "completion_tokens": total_tokens,
        "tokens_per_second": total_tokens / wall if wall else 0.0,
        "tokens_per_sample": total_tokens / max(1, len(items) * n),
        "truncated_share": sum(s["finish_reason"] == "length" for r in records if r for s in r["samples"])
        / max(1, len(items) * n),
        "failed_items": failed,
    }
    return [r for r in records if r is not None], stats


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _pct(x: float) -> str:
    return f"{100 * x:.1f}"


def _table(title: str, groups: dict[str, Any]) -> str:
    lines = [f"### {title}", "", "| group | n | accuracy % | 95 % CI |", "|---|---|---|---|"]
    for k, g in groups.items():
        lines.append(f"| {k} | {g['n']} | {_pct(g['acc'])} | {_pct(g['ci95'][0])}–{_pct(g['ci95'][1])} |")
    return "\n".join(lines) + "\n"


def summary_markdown(config: dict[str, Any], summary: dict[str, Any]) -> str:
    a = summary["acc_first_sample"]
    out = [
        f"# {config['model']} · {config['mode']} · {config['split']}",
        "",
        f"**Accuracy: {_pct(a['acc'])} %** (95 % CI {_pct(a['ci95'][0])}–{_pct(a['ci95'][1])}), "
        f"n = {a['n']}, temperature {config['temperature']}, max_tokens {config['max_tokens']}",
        "",
        f"Tokens/sample {summary['stats']['tokens_per_sample']:.0f} · "
        f"throughput {summary['stats']['tokens_per_second']:.0f} tok/s · "
        f"truncated {_pct(summary['stats']['truncated_share'])} % · "
        f"wall {summary['stats']['wall_seconds'] / 60:.1f} min",
        "",
    ]
    if "pass_at_k" in summary:
        out.append("pass@k: " + ", ".join(f"pass@{k} {_pct(v)} %" for k, v in summary["pass_at_k"].items()) + "\n")
    out.append("Failure reasons (all samples): " + ", ".join(
        f"{k} {_pct(v)} %" for k, v in summary["failure_reasons"].items()) + "\n")
    if "pot" in summary:
        p = summary["pot"]
        out.append(f"PoT: no code block {_pct(p['no_code_block'])} %, runtime error {_pct(p['runtime_error'])} %, "
                   f"timeout {_pct(p['timeout'])} %\n")
    for key, title in [("by_family", "By family"), ("by_difficulty", "By difficulty"),
                       ("by_unit_mode", "By unit mode"), ("by_ood_kind", "By OOD kind"),
                       ("by_template", "By template")]:
        out.append(_table(title, summary[key]))
    return "\n".join(out)


def load_items(data_dir: Path, split: str, limit: int | None) -> list[dict[str, Any]]:
    path = data_dir / f"{split}.jsonl"
    if not path.exists():
        sys.exit(f"{path} not found. Generate the data first: python -m certiflight.generate --out {data_dir}")
    items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    # Test files are written round-robin over templates, so a prefix stays balanced.
    return items[:limit] if limit else items


# Arguments that define what a run measures; --resume takes them from the run's config.json.
_RUN_KEYS = ("model", "mode", "split", "data", "limit", "n", "temperature", "top_p", "max_tokens",
             "no_think", "no_system", "exec_timeout", "tag")


def _read_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:  # the last line of an interrupted write
            continue
    return out


def _write_outputs(run_dir: Path, config: dict[str, Any], records: list[dict[str, Any]],
                   stats: dict[str, float]) -> dict[str, Any]:
    summary = compute_summary(records)
    summary["stats"] = stats
    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    with (run_dir / "results.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (run_dir / "summary.md").write_text(summary_markdown(config, summary))
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--mode", choices=list(SYSTEMS), default="cot")
    ap.add_argument("--split", default="test_id")
    ap.add_argument("--data", type=Path, default=Path("data/v0"))
    ap.add_argument("--limit", type=int, default=None, help="evaluate only the first N items")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"))
    ap.add_argument("--n", type=int, default=1, help="samples per item (use >1 with temperature >0 for pass@k)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--concurrency", type=int, default=None,
                    help="requests in flight (default 32). For long thinking runs use about twice the "
                         "'Maximum concurrency' vLLM prints at startup")
    ap.add_argument("--timeout", type=float, default=None,
                    help="seconds to wait for one response before giving up on it (default 3600)")
    ap.add_argument("--no-think", action="store_true", help="disable thinking mode (Qwen3-style chat templates)")
    ap.add_argument("--no-system", action="store_true", help="put the instructions in the user turn")
    ap.add_argument("--extra-body", default="{}", help="JSON merged into each request body")
    ap.add_argument("--exec-timeout", type=float, default=10.0)
    ap.add_argument("--out", type=Path, default=Path("runs"))
    ap.add_argument("--tag", default="", help="free-text label added to the run folder name")
    ap.add_argument("--resume", type=Path, default=None, metavar="RUN_DIR",
                    help="continue a stopped run in RUN_DIR with its own settings; only --base-url, --api-key, "
                         "--concurrency and --timeout may be given again")
    args = ap.parse_args(argv)

    if args.resume:
        run_dir = args.resume
        if not (run_dir / "config.json").exists():
            sys.exit(f"{run_dir / 'config.json'} not found: --resume needs a run folder made by this script")
        config = json.loads((run_dir / "config.json").read_text())
        for k in _RUN_KEYS:
            if k in config:
                setattr(args, k, Path(config[k]) if k == "data" else config[k])
        extra = config.get("extra_body", {})
        if isinstance(extra, str):
            extra = json.loads(extra)
        previous = _read_records(run_dir / "results.partial.jsonl") or _read_records(run_dir / "results.jsonl")
        previous = [r for r in previous if not any(s.get("finish_reason") == "error" for s in r["samples"])]
    else:
        if not args.model:
            ap.error("--model is required (or --resume RUN_DIR)")
        extra = json.loads(args.extra_body)
        if args.no_think:
            extra.setdefault("chat_template_kwargs", {})["enable_thinking"] = False
        slug = re.sub(r"[^A-Za-z0-9._-]+", "-", args.model.split("/")[-1])
        name = f"{datetime.now():%Y%m%d-%H%M%S}_{slug}_{args.mode}_{args.split}" + (f"_{args.tag}" if args.tag else "")
        run_dir = args.out / name
        config = {}
        previous = []
    args.concurrency = args.concurrency or config.get("concurrency") or 32
    args.timeout = args.timeout or config.get("timeout") or 3600.0

    all_items = load_items(args.data, args.split, args.limit)
    done_ids = {r["id"] for r in previous}
    items = [it for it in all_items if it["id"] not in done_ids]

    manifest_path = args.data / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    config = {
        **config,
        **{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k not in ("api_key", "resume")},
        "extra_body": extra,
        "n_items": len(all_items),
        "certiflight_version": __version__,
        "git_commit": config.get("git_commit") or _git_commit(),
        "data_sha256": manifest.get("splits", {}).get(args.split, {}).get("sha256"),
        "timestamp": config.get("timestamp") or datetime.now().isoformat(timespec="seconds"),
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    partial = run_dir / "results.partial.jsonl"
    with partial.open("w", encoding="utf-8") as f:  # rewrite with what is known to be good
        for r in previous:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    saved = len(previous)
    partial_f = partial.open("a", encoding="utf-8")

    def save(rec: dict[str, Any]) -> None:
        nonlocal saved
        partial_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        partial_f.flush()
        saved += 1

    complete = make_openai_client(args.base_url, args.model, args.temperature, args.top_p, args.max_tokens, extra,
                                  args.api_key, timeout=args.timeout)
    what = f"{len(items)} items of {args.split}" + (f" ({len(previous)} already done)" if previous else "")
    print(f"Evaluating {args.model} [{args.mode}] on {what}, {args.concurrency} at a time -> {run_dir}",
          file=sys.stderr, flush=True)
    elapsed_before = float(config.get("elapsed_seconds", 0.0))
    t0 = time.perf_counter()
    try:
        new, stats = evaluate(items, complete, args.mode, args.n, args.concurrency, not args.no_system,
                              args.exec_timeout, on_record=save)
    except (KeyboardInterrupt, AbortRun) as e:
        partial_f.close()
        config["elapsed_seconds"] = elapsed_before + time.perf_counter() - t0
        (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        why = "Stopped." if isinstance(e, KeyboardInterrupt) else f"Aborted: {e}"
        print(f"\n{why}\n{saved}/{len(all_items)} items are saved. Continue with:\n"
              f"  python -m certiflight.eval --resume {run_dir}", file=sys.stderr, flush=True)
        # Threads still waiting on the server would keep the process alive; everything is on disk already.
        os._exit(130 if isinstance(e, KeyboardInterrupt) else 1)
    partial_f.close()

    order = {it["id"]: i for i, it in enumerate(all_items)}
    records = sorted(previous + new, key=lambda r: order[r["id"]])
    wall = elapsed_before + stats["wall_seconds"]
    tokens = sum(r.get("completion_tokens", 0) for r in records)
    samples = max(1, sum(len(r["samples"]) for r in records))
    stats = {
        **stats,
        "wall_seconds": wall,
        "completion_tokens": tokens,
        "tokens_per_second": tokens / wall if wall else 0.0,
        "tokens_per_sample": tokens / samples,
        "truncated_share": sum(s["finish_reason"] == "length" for r in records for s in r["samples"]) / samples,
    }
    config["elapsed_seconds"] = wall
    summary = _write_outputs(run_dir, config, records, stats)
    partial.unlink()

    a = summary["acc_first_sample"]
    print(f"\nAccuracy {100 * a['acc']:.1f} % (95 % CI {100 * a['ci95'][0]:.1f}–{100 * a['ci95'][1]:.1f}), "
          f"{stats['tokens_per_second']:.0f} tok/s -> {run_dir}", file=sys.stderr)
    if stats["failed_items"]:
        print(f"{stats['failed_items']} items failed (counted as wrong, reason request_error). Retry them with:\n"
              f"  python -m certiflight.eval --resume {run_dir}", file=sys.stderr)


if __name__ == "__main__":
    main()
