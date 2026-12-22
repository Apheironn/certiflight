#!/usr/bin/env bash
# Collect the files of the Hugging Face release in outputs/release/{model,dataset}. Uploads nothing.
#   bash scripts/stage_release.sh
set -euo pipefail
cd "$(dirname "$0")/.."
out=outputs/release
[ -e "$out" ] && { echo "$out exists already" >&2; exit 1; }

mkdir -p "$out/model" "$out/dataset"
cp checkpoints/grpo-v1/merged/* release/model/* "$out/model/"
# Training switched the key-value cache off; generation needs it.
sed -i 's/"use_cache": false/"use_cache": true/' "$out/model/config.json"
cp data/v0/{train,val,test_id,test_ood}.jsonl data/v0/manifest.json release/dataset/README.md LICENSE "$out/dataset/"

python3 - "$out/dataset" <<'CHECK'
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
for name, split in json.loads((root / "manifest.json").read_text())["splits"].items():
    assert hashlib.sha256((root / split["file"]).read_bytes()).hexdigest() == split["sha256"], name
print("dataset files match the manifest")
CHECK
ls -lh "$out"/*
