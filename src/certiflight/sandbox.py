"""Run model-written Python programs (PoT and code mode).

The program runs in a separate Python process in an empty temporary folder, with a time limit, memory and file-size
limits, a minimal environment, and network/process modules made unimportable. On Linux the process also gives up its
rights before the program starts: a new network namespace (no network at all) and Landlock rules (read only the Python
installation and system libraries, write only the temporary folder, start no other program). Where the kernel does not
offer these, only the first set of limits applies; `isolation()` tells which ones are active.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass

_CODE_RE = re.compile(r"```([A-Za-z0-9_+-]*)[ \t]*\n(.*?)```", re.DOTALL)

# Runs first in the child. Failures are ignored here and reported by `isolation()`.
_ISOLATE = """\
def _isolate():
    import ctypes, os, struct, sys
    done = []
    try:
        os.unshare(os.CLONE_NEWUSER | os.CLONE_NEWNET)
        done.append("network")
    except (OSError, AttributeError):
        pass
    if not sys.platform.startswith("linux"):
        return done
    libc = ctypes.CDLL(None, use_errno=True)
    READ, ALL = (1 << 2) | (1 << 3), (1 << 13) - 1
    attr = ctypes.create_string_buffer(struct.pack("Q", ALL))
    rules = libc.syscall(444, attr, ctypes.c_size_t(8), 0)
    if rules < 0:
        return done
    paths = {p: READ for p in (sys.prefix, sys.base_prefix, "/usr", "/lib", "/lib64", "/etc", "/dev/null", "/dev/urandom")}
    paths[os.getcwd()] = ALL & ~1
    for path, access in paths.items():
        try:
            fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
        except OSError:
            continue
        if not os.path.isdir(path):
            access &= 1 << 2
        rule = ctypes.create_string_buffer(struct.pack("=Qi", access, fd))
        libc.syscall(445, rules, 1, rule, 0)
        os.close(fd)
    if libc.prctl(38, 1, 0, 0, 0) == 0 and libc.syscall(446, rules, 0) == 0:
        done.append("files")
    os.close(rules)
    return done
_isolated = _isolate()
del _isolate
"""

# pint is imported before the blocklist is applied, because its own imports need some blocked modules.
_PRELUDE = _ISOLATE + """\
import math, pint, sys as _sys
for _m in ("socket", "subprocess", "shutil", "urllib", "http", "ctypes", "multiprocessing", "requests", "asyncio"):
    _sys.modules[_m] = None
del _m, _sys
"""

# What the code-mode prompt says is already available in the program.
_HELPERS = {"code_si": """\
from math import *
g0, R, gamma, T0, p0 = 9.80665, 287.05287, 1.4, 288.15, 101325.0
"""}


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


def run_code(code: str, timeout: float = 10.0, mode: str = "pot") -> ExecResult:
    """Run one program, with the definitions the prompt of `mode` promises."""
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONDONTWRITEBYTECODE": "1", "LANG": "C.UTF-8",
           "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}  # one thread: unshare() needs it, and it starts faster
    with tempfile.TemporaryDirectory(prefix="certiflight-pot-") as tmp:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", _PRELUDE + _HELPERS.get(mode, "") + code],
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


def isolation() -> list[str]:
    """The kernel protections a program really runs under: "network", "files" or neither."""
    return run_code("print(*_isolated)").stdout.split()
