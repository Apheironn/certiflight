#!/usr/bin/env bash
# One GRPO run: start vLLM on the start checkpoint, train against it, stop the server.
#   bash scripts/grpo.sh START_CHECKPOINT OUT_DIR [train_grpo options]
# VLLM_UTIL sets the share of GPU memory for the server; the trainer needs the rest. MAX_LEN is the longest prompt + answer.
set -euo pipefail
cd "$(dirname "$0")/.."

model=$1
out=$2
shift 2
name=$(basename "$out")
port=${PORT:-8000}
mkdir -p logs

if curl -sf "localhost:$port/v1/models" > /dev/null; then
  echo "something already serves on port $port; stop it first" >&2
  exit 1
fi

PATH="$PWD/.venv-vllm/bin:$PATH" VLLM_ALLOW_RUNTIME_LORA_UPDATING=True setsid .venv-vllm/bin/vllm serve "$model" \
  --port "$port" --max-model-len "${MAX_LEN:-2560}" --generation-config vllm \
  --gpu-memory-utilization "${VLLM_UTIL:-0.45}" --max-num-seqs 128 \
  --enable-lora --max-loras 1 --max-lora-rank 32 \
  > "logs/$name-vllm.log" 2>&1 &
server=$!
trap 'kill -- -$server 2> /dev/null || true' EXIT

until curl -sf "localhost:$port/v1/models" > /dev/null; do
  kill -0 $server 2> /dev/null || { echo "vLLM stopped, see logs/$name-vllm.log" >&2; exit 1; }
  sleep 3
done

.venv/bin/python -m certiflight.train_grpo --model "$model" --out "$out" --base-url "http://localhost:$port" "$@"
