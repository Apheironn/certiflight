#!/usr/bin/env bash
# Collect the files of the Hugging Face release in outputs/release. Uploads nothing.
#   bash scripts/stage_release.sh
# model-code, dataset-composed: new in version 2. model, dataset: only the updated cards of version 1.
set -euo pipefail
cd "$(dirname "$0")/.."
out=outputs/release
[ -e "$out" ] && { echo "$out exists already" >&2; exit 1; }

mkdir -p "$out"/{model-code,dataset-composed,model,dataset}
cp checkpoints/grpo-code-comp-v1/merged/* release/model-code/* "$out/model-code/"
# Training switched the key-value cache off; generation needs it.
sed -i 's/"use_cache": false/"use_cache": true/' "$out/model-code/config.json"
cp data/v1/{train_comp,val_comp,test_comp_new,test_comp_deep}.jsonl data/v1/manifest.json release/dataset-composed/README.md LICENSE "$out/dataset-composed/"
cp release/model/README.md "$out/model/"
cp release/dataset/README.md "$out/dataset/"

python3 - "$out/dataset-composed" <<'CHECK'
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
for name, split in json.loads((root / "manifest.json").read_text())["splits"].items():
    assert hashlib.sha256((root / split["file"]).read_bytes()).hexdigest() == split["sha256"], name
print("dataset files match the manifest")
CHECK
ls -lh "$out"/*
