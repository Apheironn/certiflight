"""Run model-written Python programs (PoT mode).

This is a guard against accidents, not a security boundary: the program runs
in a separate Python process in an empty temporary folder, with a time limit,
memory and file-size limits, a minimal environment, and network/process
modules made unimportable. That is enough for evaluating models on your own
machine. Before RL runs with many thousands of executions, put it behind a real
sandbox (e.g. bubblewrap or a container without network).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass

_CODE_RE = re.compile(r"```([A-Za-z0-9_+-]*)[ \t]*\n(.*?)```", re.DOTALL)

# pint is imported before the blocklist is applied, because its own imports need some blocked modules.
_PRELUDE = """\
import math, pint, sys as _sys
for _m in ("socket", "subprocess", "shutil", "urllib", "http", "ctypes", "multiprocessing", "requests", "asyncio"):
    _sys.modules[_m] = None
del _m, _sys
"""


@dataclass
class ExecResult:
    ran: bool
    stdout: str = ""
    stderr: str = ""
    returncode: int | None = None
    timed_out: bool = False

    def to_dict(self) -> dict:
        d = asdict(self)
        d["stdout"] = d["stdout"][-2000:]
        d["stderr"] = d["stderr"][-2000:]
        return d


def strip_thinking(text: str) -> str:
    """Drop a <think>...</think> block; keep what comes after it."""
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1]
    return text


def extract_code(text: str) -> str | None:
    """Return the program to run: the last ```python block.

    Models often add an untagged block with the output they *expect* the program to print
    ("**Output:** ```ANSWER: 12.3 mm```"), so untagged blocks are used only when there is no
    python-tagged block, and then only one that compiles.
    """
    blocks = _CODE_RE.findall(strip_thinking(text))
    tagged = [code for lang, code in blocks if lang.lower() in ("python", "py", "python3")]
    if tagged:
        return tagged[-1]
    for lang, code in reversed(blocks):
        if lang:
            continue
        try:
            compile(code, "<model>", "exec")
        except SyntaxError:
            continue
        return code
    return None


def _limits(timeout: float):  # pragma: no cover - runs in the child process
    def apply():
        import resource

        resource.setrlimit(resource.RLIMIT_CPU, (int(timeout) + 1, int(timeout) + 1))
        resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
        resource.setrlimit(resource.RLIMIT_FSIZE, (1024**2, 1024**2))

    return apply


def run_code(code: str, timeout: float = 10.0) -> ExecResult:
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONDONTWRITEBYTECODE": "1", "LANG": "C.UTF-8"}
    with tempfile.TemporaryDirectory(prefix="certiflight-pot-") as tmp:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", _PRELUDE + code],
                cwd=tmp,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
                preexec_fn=_limits(timeout) if os.name == "posix" else None,
            )
        except subprocess.TimeoutExpired as e:
            out = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
            return ExecResult(ran=True, stdout=out, timed_out=True)
    return ExecResult(ran=True, stdout=proc.stdout, stderr=proc.stderr, returncode=proc.returncode)
