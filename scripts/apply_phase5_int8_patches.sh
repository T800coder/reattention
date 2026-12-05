#!/bin/bash
# Phase 5: add fixes F1 (span_order) and F3 (rope_mix) to the INT8 package, both off by default.
# Run on the login node only when squeue is empty, AFTER the "pre" INT8 gate job has finished.
set -euo pipefail
OC=~/opencompass
PKG=$OC/opencompass/models/re_attention_int8
[ -z "$(squeue -u "$USER" -h)" ] || { echo "STOP: jobs are running"; exit 1; }
[ -z "$(git -C "$OC" status --porcelain -- opencompass/models)" ] || { echo "STOP: uncommitted model changes"; exit 1; }
[ "$(sha256sum "$PKG/cache_utils_v0921.py" | cut -d' ' -f1)" = "8eee4b2c0dc9daa5fd58edc75a865f67794f77ea7eaeb782794472dad26b45b3" ] \
  || { echo "STOP: INT8 cache file is not the pinned July INT8 file"; exit 1; }
source ~/miniconda3/etc/profile.d/conda.sh && conda activate reattention
python ~/reattention-v2/scripts/patch_fixes.py "$PKG" --int8 --check
python ~/reattention-v2/scripts/patch_fixes.py "$PKG" --int8
cd "$OC" && python -c "from opencompass.models import ReAttentionCausalLM, ReAttentionCausalLMInt8; print('import ok')"
git -C "$OC" add opencompass/models
git -C "$OC" -c user.name="Ishitva Yadav" -c user.email="24b0400@iitb.ac.in" commit -q -m "v2 study phase 5: fixes F1 and F3 in the INT8 package, off by default"
git -C "$OC" rev-parse HEAD
