"""Phase 3 verdict: does a middle-of-document fix pass the mark fixed before running?

Pass mark (set 14 Nov 2026, before any screen run): the fix's mean score minus the baseline's,
on the same 30 trials, is at least +15 points at BOTH depth 25 and depth 50.
Also reported, not part of the mark: the paired 95% bootstrap interval of that difference.

Run on Prajna from ~/opencompass after the p0 baseline and the fix runs finish:
  python ~/reattention-v2/scripts/screen_verdict.py \
      --baseline outputs/v2_p0_m0_niah64k_d25d50_n30/<ts> \
      --fix f1=outputs/v2_p3_f1_relevance/<ts> f2_31=outputs/v2_p3_f2_clip31/<ts> \
      --out ~/v2_runs/screen_verdict.json
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from reattn_v2.stats import paired_diff_ci  # noqa: E402

PASS_POINTS = 15.0
DEPTHS = {"25": "Length64000Depth25_origin_en_128k", "50": "Length64000Depth50_origin_en_128k"}


def verdict(base_table, fix_table):
    rows, ok = {}, True
    for depth, abbr in DEPTHS.items():
        b, f = base_table[abbr], fix_table[abbr]
        if b["golds"] != f["golds"] or b["n"] != f["n"]:
            raise SystemExit(f"depth {depth}: trials differ between runs; no paired comparison")
        diff, lo, hi = paired_diff_ci(f["scores"], b["scores"])
        passed = diff >= PASS_POINTS
        ok &= passed
        rows[depth] = dict(n=b["n"], baseline=b["mean"], fix=f["mean"], diff=diff, ci95=[lo, hi],
                           passes=passed, ci_excludes_zero=lo > 0)
    return ok, rows


def main():
    from score_with_ci import score_run
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--fix", nargs="+", required=True, help="name=run_dir")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    _, base = score_run(a.baseline)
    result = {"pass_mark": f"mean diff >= +{PASS_POINTS} at depths 25 and 50", "baseline": a.baseline, "fixes": {}}
    for item in a.fix:
        name, path = item.split("=", 1)
        _, table = score_run(path)
        ok, rows = verdict(base, table)
        result["fixes"][name] = dict(run=path, passes=ok, depths=rows)
        for d, r in rows.items():
            print(f"{name:<10} depth {d}: {r['baseline']:6.2f} -> {r['fix']:6.2f}  diff {r['diff']:+6.2f} "
                  f"[{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]  n={r['n']}")
        print(f"{name:<10} {'PASSES' if ok else 'does not pass'}")
    json.dump(result, open(a.out, "w"), indent=1)
    print("written", a.out)


if __name__ == "__main__":
    main()
