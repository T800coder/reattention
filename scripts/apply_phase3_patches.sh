#!/bin/bash
# Phase 3 start: add fixes F1 (span_order) and F3 (rope_mix) to the 16-bit package.
# Both are off by default; the gate job after this proves the default path is unchanged on GPU.
# Run on the login node only when squeue is empty and phases 0-2 are finished.
set -euo pipefail
OC=~/opencompass
PKG=$OC/opencompass/models/re_attention
[ -z "$(squeue -u "$USER" -h)" ] || { echo "STOP: jobs are running"; exit 1; }
[ -z "$(git -C "$OC" status --porcelain -- opencompass/models)" ] || { echo "STOP: uncommitted model changes"; exit 1; }
source ~/miniconda3/etc/profile.d/conda.sh && conda activate reattention
python ~/reattention-v2/scripts/patch_fixes.py "$PKG" --check
python ~/reattention-v2/scripts/patch_fixes.py "$PKG"
cd "$OC" && python -c "from opencompass.models import ReAttentionCausalLM; print('import ok')"
grep -n "additional_params" "$PKG/re_attention_llama.py" | head
git -C "$OC" add opencompass/models
git -C "$OC" -c user.name="Ishitva Yadav" -c user.email="local@prajna" commit -q -m "v2 study: fixes F1 (span_order) and F3 (rope_mix), off by default"
git -C "$OC" rev-parse HEAD
