#!/bin/bash
# Phase 4: download Meta-Llama-3-8B-Instruct to the cluster (login node; compute nodes are offline).
# Before running: accept Meta's licence for meta-llama/Meta-Llama-3-8B-Instruct on huggingface.co,
# create a read token there, then in your own terminal:  export HF_TOKEN=...   (never paste it in chat)
set -euo pipefail
: "${HF_TOKEN:?export HF_TOKEN in your shell first}"
DEST=/home/rethinkingai-self/24b0400/models/Meta-Llama-3-8B-Instruct
source ~/miniconda3/etc/profile.d/conda.sh && conda activate reattention
huggingface-cli download meta-llama/Meta-Llama-3-8B-Instruct --local-dir "$DEST" --exclude "original/*"
python - "$DEST" <<'PY'
import json, sys
c = json.load(open(f"{sys.argv[1]}/config.json"))
print("max_position_embeddings", c["max_position_embeddings"], "rope_theta", c["rope_theta"],
      "heads", c["num_attention_heads"], "kv_heads", c["num_key_value_heads"])
assert c["max_position_embeddings"] == 8192, "expected the 8K-window model"
PY
du -sh "$DEST"
