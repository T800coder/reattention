#!/bin/bash
# Copy this repo's OpenCompass configs into ~/opencompass. Refuses to overwrite a different file.
set -euo pipefail
OC=~/opencompass
R=~/reattention-v2/configs
put() {
  local src=$1 dst=$2
  if [ -e "$dst" ] && ! cmp -s "$src" "$dst"; then echo "STOP: $dst exists and differs"; exit 1; fi
  cp "$src" "$dst"; echo "installed $dst"
}
for f in "$R"/eval/*.py; do put "$f" "$OC/eval/$(basename "$f")"; done
for f in "$R"/needlebench/*.py; do put "$f" "$OC/opencompass/configs/datasets/needlebench/needlebench/$(basename "$f")"; done
git -C "$OC" add eval opencompass/configs
git -C "$OC" -c user.name="Ishitva Yadav" -c user.email="local@prajna" commit -q -m "v2 study: install configs" || echo "nothing new to commit"
git -C "$OC" rev-parse HEAD
