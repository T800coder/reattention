#!/bin/bash
# Sourced at the top of every v2 job. Records what ran and refuses to run uncommitted code.
# Usage inside a job script:  source ~/reattention-v2/scripts/job_preamble.sh <eval_config_or_label> <native_window>

OC=~/opencompass
LABEL=${1:?label}
NATIVE=${2:-4096}
MAN=~/v2_runs/${SLURM_JOB_ID:-manual_$(date +%s)}
mkdir -p "$MAN"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate reattention
set -euo pipefail
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TIKTOKEN_CACHE_DIR=/home/rethinkingai-self/24b0400/.cache/tiktoken
export PYTHONPATH=~/reattention-v2:${PYTHONPATH:-}

{
  echo "label: $LABEL"
  echo "job: ${SLURM_JOB_ID:-none}  node: $(hostname)  start: $(date -Is)"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  echo "opencompass commit: $(git -C "$OC" rev-parse HEAD)  branch: $(git -C "$OC" branch --show-current)"
  echo "reattention-v2 commit: $(git -C ~/reattention-v2 rev-parse HEAD 2>/dev/null || echo 'not a git repo')"
  sha256sum "$OC"/opencompass/models/re_attention/*.py "$OC"/opencompass/models/re_attention_int8/*.py 2>/dev/null
} > "$MAN/manifest.txt"

DIRTY=$(git -C "$OC" status --porcelain -- opencompass/models opencompass/configs opencompass/datasets eval)
if [ -n "$DIRTY" ]; then
  echo "REFUSED: uncommitted changes in shared code:" | tee -a "$MAN/manifest.txt"
  echo "$DIRTY" | tee -a "$MAN/manifest.txt"
  exit 3
fi

if [ -f "$OC/eval/$LABEL" ]; then
  python ~/reattention-v2/scripts/guard_config.py "$OC/eval/$LABEL" --native-window "$NATIVE" | tee -a "$MAN/manifest.txt"
fi
cd "$OC"
echo "manifest: $MAN/manifest.txt"
