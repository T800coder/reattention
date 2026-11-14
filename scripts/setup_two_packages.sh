#!/bin/bash
# Split the cluster code into two packages so no job ever depends on swapping a file:
#   opencompass/models/re_attention       16-bit KV cache (pre-INT8 cache file restored)
#   opencompass/models/re_attention_int8  INT8 KV cache (the live July file), class ReAttentionCausalLMInt8
# Then commit both to a local git branch so every job can log exactly what it ran.
#
# Run ONLY after reading the output of check_cluster_state.sh, and only when squeue is empty.
# Every step checks its precondition and stops on the first surprise.

set -euo pipefail
OC=~/opencompass
M=$OC/opencompass/models
PKG=$M/re_attention
INT8=$M/re_attention_int8
BAK=$PKG/cache_utils_v0921.py.bak_before_int8_kv

fail() { echo "STOP: $1"; exit 1; }

[ -z "$(squeue -u "$USER" -h)" ] || fail "jobs are running; shared code must not change under them"
[ -f "$BAK" ] || fail "pre-INT8 backup $BAK not found"
grep -q "_quantize_kv" "$PKG/cache_utils_v0921.py" || fail "live cache file is not the INT8 version; report this before going on"
[ ! -e "$INT8" ] || fail "$INT8 already exists"
grep -q "BLOCK_M = 128\|BLOCK_M=128" "$PKG/einsum_topk_fuse20240907.py" || echo "WARNING: could not confirm BLOCK_M=128 in the kernel file; check the state report"

echo "1. Copy the live (INT8) package to re_attention_int8"
cp -r "$PKG" "$INT8"
rm -f "$INT8"/*.bak* "$INT8"/*.int8_live_copy
rm -rf "$INT8/__pycache__"
sed -i 's/^class ReAttentionCausalLM(HuggingFaceCausalLM):/class ReAttentionCausalLMInt8(HuggingFaceCausalLM):/' "$INT8/re_attention_wrapper.py"
grep -q "^class ReAttentionCausalLMInt8(HuggingFaceCausalLM):" "$INT8/re_attention_wrapper.py" || fail "class rename did not apply"

echo "2. Restore the 16-bit cache file in re_attention (live INT8 copy kept beside it)"
cp "$PKG/cache_utils_v0921.py" "$PKG/cache_utils_v0921.py.int8_live_copy"
cp "$BAK" "$PKG/cache_utils_v0921.py"
cmp -s "$PKG/cache_utils_v0921.py.int8_live_copy" "$INT8/cache_utils_v0921.py" || fail "INT8 copy differs from the live file"
! grep -q "_quantize_kv" "$PKG/cache_utils_v0921.py" || fail "16-bit package still contains INT8 code"

echo "3. Register the INT8 class"
grep -q "ReAttentionCausalLMInt8" "$M/__init__.py" || \
  echo "from .re_attention_int8.re_attention_wrapper import ReAttentionCausalLMInt8  # noqa: F401" >> "$M/__init__.py"

echo "4. Import check"
source ~/miniconda3/etc/profile.d/conda.sh && conda activate reattention
cd "$OC"
python -c "from opencompass.models import ReAttentionCausalLM, ReAttentionCausalLMInt8; print('both classes import')"

echo "5. Commit to a local branch (nothing is pushed anywhere)"
git -C "$OC" checkout -B v2-study
git -C "$OC" add opencompass/models opencompass/configs eval
git -C "$OC" -c user.name="Ishitva Yadav" -c user.email="local@prajna" commit -q -m "v2 study: split 16-bit and INT8 ReAttention packages" || echo "nothing to commit"
git -C "$OC" rev-parse HEAD

echo "6. Hashes for the record"
sha256sum "$PKG/cache_utils_v0921.py" "$INT8/cache_utils_v0921.py" "$BAK"
echo "Done. Paste this output into the findings file."
