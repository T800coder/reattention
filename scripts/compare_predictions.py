"""Compare saved predictions of two runs, trial by trial. Used for reproduction checks.

  python compare_predictions.py NEW.json OLD.json [--first 10]

Exits 1 if any compared trial differs (prompt or prediction). Wording can differ between
runs of the same code (seen in July, findings section 8.3), so this is a report, not the
pass mark; the pass mark compares scores (RUNBOOK.md step 6).
"""
import argparse
import json
import sys

ap = argparse.ArgumentParser()
ap.add_argument("new")
ap.add_argument("old")
ap.add_argument("--first", type=int, default=None, help="compare only trials 0..N-1")
a = ap.parse_args()

new, old = json.load(open(a.new)), json.load(open(a.old))
keys = sorted(set(new) & set(old), key=int)
if a.first is not None:
    keys = [k for k in keys if int(k) < a.first]
bad = 0
for k in keys:
    same_prompt = new[k]["origin_prompt"] == old[k]["origin_prompt"]
    same_pred = new[k]["prediction"] == old[k]["prediction"]
    if not (same_prompt and same_pred):
        bad += 1
        print(f"trial {k}: prompt {'same' if same_prompt else 'DIFFERENT'}, prediction {'same' if same_pred else 'DIFFERENT'}")
        if not same_pred:
            print("   old:", old[k]["prediction"][:100].replace("\n", " "))
            print("   new:", new[k]["prediction"][:100].replace("\n", " "))
print(f"{len(keys) - bad}/{len(keys)} trials identical")
sys.exit(1 if bad else 0)
