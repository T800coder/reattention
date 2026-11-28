#!/bin/bash
# Generate configs for the given phases, copy them and the dataset files into ~/opencompass,
# verify each against its July base, and commit. Refuses to overwrite a different file.
#   bash ~/reattention-v2/scripts/install_configs.sh 0 1
set -euo pipefail
OC=~/opencompass
R=~/reattention-v2/configs
put() {
  local src=$1 dst=$2
  if [ -e "$dst" ] && ! cmp -s "$src" "$dst"; then echo "STOP: $dst exists and differs"; exit 1; fi
  cp "$src" "$dst"; echo "installed $dst"
}
python3 ~/reattention-v2/scripts/make_configs.py --phase "$@" --base-dir "$OC/eval"
for f in "$R"/generated/*.py; do put "$f" "$OC/eval/$(basename "$f")"; done
for f in "$R"/needlebench/*.py; do put "$f" "$OC/opencompass/configs/datasets/needlebench/needlebench/$(basename "$f")"; done
cd "$OC"
source ~/miniconda3/etc/profile.d/conda.sh && conda activate reattention
NAMES=$(python3 -c "import sys; sys.path.insert(0, '$HOME/reattention-v2'); from reattn_v2.runs import RUNS; print(' '.join(r.name for r in RUNS if r.phase in sys.argv[1:]))" "$@")
python ~/reattention-v2/scripts/verify_derived.py $NAMES || { echo "STOP: verification failed; configs copied but NOT committed"; exit 1; }
git -C "$OC" add eval opencompass/configs
git -C "$OC" -c user.name="Ishitva Yadav" -c user.email="local@prajna" commit -q -m "v2 study: install configs" || echo "nothing new to commit"
git -C "$OC" rev-parse HEAD
