#!/usr/bin/env bash
# Serve the final model with vLLM as "certiflight" on port 8000 (stop with Ctrl+C).
#   bash scripts/serve.sh [CHECKPOINT] [vllm options]
# VLLM_UTIL sets the share of GPU memory; the rest is left to other programs.
set -euo pipefail
cd "$(dirname "$0")/.."
model=${1:-checkpoints/grpo-code-comp-v1/merged}
[ $# -gt 0 ] && shift
PATH="$PWD/.venv-vllm/bin:$PATH" exec vllm serve "$model" --served-model-name certiflight \
  --host 127.0.0.1 --port "${PORT:-8000}" --max-model-len 4096 --generation-config vllm \
  --gpu-memory-utilization "${VLLM_UTIL:-0.5}" "$@"
