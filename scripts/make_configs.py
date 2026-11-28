"""Generate every v2 eval config from its July base (run on Prajna, from anywhere).

  python ~/reattention-v2/scripts/make_configs.py --phase 0 1      # writes ~/reattention-v2/configs/generated/
  python ~/reattention-v2/scripts/make_configs.py --all --base-dir ~/opencompass/eval

Then install_configs.sh copies them into ~/opencompass/eval and verify_derived.py checks each.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from reattn_v2.derive import derive  # noqa: E402
from reattn_v2.runs import RUNS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--base-dir", default=os.path.expanduser("~/opencompass/eval"))
ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "configs", "generated"))
g = ap.add_mutually_exclusive_group(required=True)
g.add_argument("--phase", nargs="+")
g.add_argument("--all", action="store_true")
a = ap.parse_args()

os.makedirs(a.out_dir, exist_ok=True)
for r in RUNS:
    if not a.all and r.phase not in a.phase:
        continue
    base_path = os.path.join(a.base_dir, r.base)
    if not os.path.exists(base_path):
        sys.exit(f"STOP: base config {base_path} not found (needed by {r.name})")
    out = os.path.join(a.out_dir, r.filename)
    open(out, "w").write(derive(open(base_path).read(), r))
    print(f"phase {r.phase}  {r.filename}  <- {r.base}")
