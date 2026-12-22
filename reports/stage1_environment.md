# Stage 1: environment check (RTX 5080, WSL2)

Date: 2026-12-15. Output of `scripts/gpu_smoke_test.py`, plus `pytest`.

| Item | Result |
|---|---|
| OS | Windows + WSL2, Ubuntu 24.04 (kernel 6.18.58.1-microsoft-standard-WSL2), glibc 2.39 |
| Python | 3.12.3 |
| GPU | NVIDIA GeForce RTX 5080, compute capability 12.0, 15.89 GB usable VRAM |
| PyTorch | 2.11.0+cu128, wheel includes `sm_120` ✅ |
| bf16 | supported ✅ |
| bf16 matmul (8192², measured) | **116.5 TFLOPS** |
| transformers / trl / peft | 5.27.1 / 1.20.0 / 0.22.0 |
| datasets / accelerate | 5.2.0 / 1.16.0 |
| Tests | 127 passed |

Not installed yet (expected, not in the `train` extra): vLLM, Unsloth, flash-attn, bitsandbytes.

## Decisions

* The code lives in the Linux filesystem (`~/certiflight`), not under `/mnt/*`, for I/O speed.
* vLLM goes into its own virtual environment (`.venv-vllm`) for now, because it pins its own PyTorch
  version. Evaluation talks to it through its OpenAI-compatible server, so the training environment stays
  untouched. Whether GRPO runs on TRL + vLLM or on Unsloth is decided in stage 3.

## vLLM check

* vLLM **0.35.0** installed in `.venv-vllm`, serves `Qwen/Qwen3-1.7B` on the 5080 under WSL2. ✅
* `/no_think` / `enable_thinking=false` gives an empty `<think></think>` block, as expected.
* The model's `generation_config.json` overrides vLLM's sampling defaults (temperature 0.6, top_k 20);
  start the server with `--generation-config vllm` so the evaluation's own settings apply.
* WSL2 sees **15 GB RAM** (+4 GB swap). Enough for ≤4B models; check again before loading 8B checkpoints.
* Throughput is measured by the first evaluation run (the server log's 10-second average is not a benchmark).

## Next

1. First evaluation run with Qwen3-1.7B; record tokens/s.
2. Install bitsandbytes in `.venv`; re-run the smoke test (4-bit forward check).
3. Check WSL2's memory limit (`free -g`); raise it in `%UserProfile%\.wslconfig` if needed for 8B models.
