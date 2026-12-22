"""Check that the GPU software stack works before any real run.

    python scripts/gpu_smoke_test.py

Prints a JSON report. Every check is independent, so one missing library does not hide the others.
"""

from __future__ import annotations

import importlib
import json
import platform
import time


def check_torch() -> dict:
    import torch

    out: dict = {"torch": torch.__version__, "cuda_build": torch.version.cuda, "cuda_available": torch.cuda.is_available()}
    if not torch.cuda.is_available():
        return out
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(dev)
    out.update(
        gpu=props.name,
        compute_capability=f"{props.major}.{props.minor}",
        vram_gb=round(props.total_memory / 1024**3, 2),
        bf16=torch.cuda.is_bf16_supported(),
        arch_list=torch.cuda.get_arch_list(),
    )
    # Blackwell consumer cards are sm_120; the wheel must include it.
    out["sm_120_in_wheel"] = any(a.startswith("sm_120") for a in out["arch_list"])

    n = 8192
    a = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
    b = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
    for _ in range(3):
        a @ b
    torch.cuda.synchronize()
    t = time.perf_counter()
    iters = 20
    for _ in range(iters):
        a @ b
    torch.cuda.synchronize()
    out["bf16_matmul_tflops"] = round(2 * n**3 * iters / (time.perf_counter() - t) / 1e12, 1)
    return out


def check_module(name: str) -> str:
    try:
        mod = importlib.import_module(name)
        return getattr(mod, "__version__", "installed")
    except Exception as e:  # report, don't crash
        return f"NOT OK: {type(e).__name__}: {e}"[:200]


def check_bnb_4bit() -> str:
    try:
        import bitsandbytes as bnb
        import torch

        layer = bnb.nn.Linear4bit(256, 256, compute_dtype=torch.bfloat16).cuda()
        layer(torch.randn(4, 256, device="cuda", dtype=torch.bfloat16))
        return "ok"
    except Exception as e:
        return f"NOT OK: {type(e).__name__}: {e}"[:200]


def main() -> None:
    report: dict = {"python": platform.python_version(), "os": platform.platform()}
    try:
        report["torch"] = check_torch()
    except Exception as e:
        report["torch"] = f"NOT OK: {e}"
    for name in ("transformers", "trl", "peft", "datasets", "accelerate", "vllm", "unsloth", "flash_attn", "pint"):
        report[name] = check_module(name)
    report["bitsandbytes_4bit_forward"] = check_bnb_4bit()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
