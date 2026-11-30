#!/bin/bash
# Split the cluster code into two packages so no job ever depends on swapping a file:
#   opencompass/models/re_attention       16-bit KV cache (live cache file, which is the pre-INT8 version)
#   opencompass/models/re_attention_int8  INT8 KV cache, class ReAttentionCausalLMInt8
#
# Source of the INT8 cache file (state check of 30 Nov 2026): the live file had been
# restored to the pre-INT8 backup on 29 Jul 14:57, so the July INT8 code survives only in
# cache_utils_v0921.py.bak_before_selection_debug (saved 29 Jul 14:07, after the last July
# INT8 job ended). Its diff against the pre-INT8 backup is 129 lines, the count recorded
# before INT8 job 271837. Both files are pinned by sha256 below; any other content stops.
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
INT8_SRC=$PKG/cache_utils_v0921.py.bak_before_selection_debug
SHA_16BIT=4b5194ba12db8c01e33b731e5f6e0945bad3462f0b0b452bb6e40f070c145b9a
SHA_INT8=8eee4b2c0dc9daa5fd58edc75a865f67794f77ea7eaeb782794472dad26b45b3

fail() { echo "STOP: $1"; exit 1; }

[ -z "$(squeue -u "$USER" -h)" ] || fail "jobs are running; shared code must not change under them"
[ -f "$BAK" ] || fail "pre-INT8 backup $BAK not found"
[ -f "$INT8_SRC" ] || fail "INT8 source $INT8_SRC not found"
sha() { sha256sum "$1" | cut -d' ' -f1; }
[ "$(sha "$BAK")" = "$SHA_16BIT" ] || fail "pre-INT8 backup hash changed"
[ "$(sha "$PKG/cache_utils_v0921.py")" = "$SHA_16BIT" ] || fail "live cache file is not the pinned pre-INT8 version"
[ "$(sha "$INT8_SRC")" = "$SHA_INT8" ] || fail "INT8 source hash is not the pinned July INT8 file"
[ "$(diff "$BAK" "$INT8_SRC" | wc -l)" -eq 129 ] || fail "INT8 source diff is not the recorded 129 lines"
grep -q "_quantize_kv" "$INT8_SRC" || fail "INT8 source has no _quantize_kv"
[ ! -e "$INT8" ] || fail "$INT8 already exists"
grep -q "BLOCK_M = 128\|BLOCK_M=128" "$PKG/einsum_topk_fuse20240907.py" || echo "WARNING: could not confirm BLOCK_M=128 in the kernel file; check the state report"

echo "1. Copy the package to re_attention_int8 and put the pinned INT8 cache file in it"
cp -r "$PKG" "$INT8"
rm -f "$INT8"/*.bak*
rm -rf "$INT8/__pycache__"
cp "$INT8_SRC" "$INT8/cache_utils_v0921.py"
[ "$(sha "$INT8/cache_utils_v0921.py")" = "$SHA_INT8" ] || fail "INT8 package cache file is not the pinned file"
sed -i 's/^class ReAttentionCausalLM(HuggingFaceCausalLM):/class ReAttentionCausalLMInt8(HuggingFaceCausalLM):/' "$INT8/re_attention_wrapper.py"
grep -q "^class ReAttentionCausalLMInt8(HuggingFaceCausalLM):" "$INT8/re_attention_wrapper.py" || fail "class rename did not apply"

echo "2. 16-bit package: live cache file is already the pre-INT8 version (checked above); unchanged"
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
sha256sum "$PKG/cache_utils_v0921.py" "$INT8/cache_utils_v0921.py" "$BAK" "$INT8_SRC"
echo "Done. Paste this output into the findings file."
