#!/bin/bash
# Read-only snapshot of the code state on Prajna. Changes nothing.
# Run on the login node:
#   bash ~/reattention-v2/scripts/check_cluster_state.sh > ~/v2_state_$(date +%F).txt 2>&1
# then copy that file back to the Mac.

set -u
OC=~/opencompass
PKG=$OC/opencompass/models/re_attention

section() { echo; echo "===== $1"; }

section "host and time"
hostname; date

section "running jobs (any edit to shared code must wait until this is empty)"
squeue -u "$USER"

section "opencompass git state"
git -C "$OC" rev-parse HEAD 2>&1
git -C "$OC" branch --show-current 2>&1
git -C "$OC" status --porcelain -- opencompass/models opencompass/configs eval 2>&1 | head -60

section "re_attention package files and backups"
ls -la "$PKG"

section "sha256 of package files and backups"
sha256sum "$PKG"/*.py "$PKG"/*.bak* 2>/dev/null

section "is the INT8 patch live in cache_utils_v0921.py? (count of _quantize_kv)"
grep -c "_quantize_kv" "$PKG/cache_utils_v0921.py"

section "diff: pre-INT8 backup vs live cache file (changed-line count, then diff header lines)"
if [ -f "$PKG/cache_utils_v0921.py.bak_before_int8_kv" ]; then
  diff "$PKG/cache_utils_v0921.py.bak_before_int8_kv" "$PKG/cache_utils_v0921.py" | grep -c '^[<>]'
  diff "$PKG/cache_utils_v0921.py.bak_before_int8_kv" "$PKG/cache_utils_v0921.py" | grep -E '^[0-9]' | head -40
else
  echo "backup .bak_before_int8_kv NOT FOUND"
fi

section "leftover debug prints in cache file (expect none)"
grep -n "print(" "$PKG/cache_utils_v0921.py" | grep -i -E "fetch|debug|probe|seq_ids" || echo "none"

section "Triton kernel tuning (dgx/A100 expects BLOCK_M=128, BLOCK_N=128, num_stages=3)"
grep -n -E "BLOCK_M|BLOCK_N|num_stages" "$PKG/einsum_topk_fuse20240907.py" | head -20

section "model dtype actually used by the wrapper (upstream hard-codes float16)"
grep -n "from_pretrained(path, torch_dtype" "$PKG/re_attention_wrapper.py"

section "attn_temperature read path (expect additional_params)"
grep -n "attn_temperature" "$PKG/re_attention_llama.py"

section "eager-path static cache fix"
grep -n "using_static_cache =" "$PKG/re_attention_llama.py"

section "tail of opencompass/models/__init__.py"
tail -5 "$OC/opencompass/models/__init__.py"

section "July base configs used by make_configs.py (model block of each)"
for f in eval_reattn_mini.py eval_reattn_mini_fullattn_ntk8.py eval_reattn_niah_phase2_64k.py; do
  echo "--- $f"
  if [ -f "$OC/eval/$f" ]; then sha256sum "$OC/eval/$f"; grep -n -E "abbr=|local_size|recall_clip|rope_scaling|long_bench_cat|max_out_len|work_dir|import .*datasets" "$OC/eval/$f"
  else echo "MISSING"; fi
done

section "needlebench dataset config folder"
ls "$OC/opencompass/configs/datasets/needlebench/needlebench/" 2>&1 | head -40

section "LongBench dataset configs available"
ls "$OC/opencompass/configs/datasets/longbench/"

section "July output folders"
ls "$OC/outputs/"

section "July NIAH prediction files the profiler will reuse"
ls -la "$OC"/outputs/niah_phase2_32k/20260727_144505/predictions/*/Length32000Depth50_origin_en_128k.json \
       "$OC"/outputs/niah_phase2_64k/20260727_144505/predictions/*/Length64000Depth50_origin_en_128k.json \
       "$OC"/outputs/niah_phase2_128k_int8/20260728_133747/predictions/*/Length128000Depth50_origin_en_128k.json \
       "$OC"/outputs/niah_phase2_200k_int8/20260728_201659/predictions/*/Length200000Depth50_origin_en_128k.json 2>&1

section "software versions"
source ~/miniconda3/etc/profile.d/conda.sh && conda activate reattention
python - <<'EOF'
import torch, transformers
print("torch", torch.__version__, "transformers", transformers.__version__)
try:
    import flash_attn; print("flash_attn", flash_attn.__version__)
except Exception as e:
    print("flash_attn import failed:", e)
try:
    import mmengine, opencompass; print("mmengine", mmengine.__version__, "opencompass", getattr(opencompass, "__version__", "?"))
except Exception as e:
    print("opencompass import failed:", e)
EOF

section "disk quota"
quota -s 2>/dev/null || df -h ~ | tail -1
