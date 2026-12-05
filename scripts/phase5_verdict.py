"""Phase 5 verdict for one fix (F1 or F3). Criteria fixed on 5 Dec 2026, before any Phase 5 run.

Inputs are paired files from score_with_ci.py --compare (fix run minus baseline run):
  --niah64   fix 64K 5-depth run vs July 271582
  --niah128  fix 128K INT8 run vs July 272261 (or vs p5_m0_int8_niah128k)
  --lb       one or more LongBench files (fix vs 270989 on the first 4 tasks, vs 422491 on the last 4)

Criteria (all must hold for "CONFIRMED"):
  1. 64K helps the middle: mean gain >= +15 points at depths 25 and 50 (the Phase 3 mark).
  2. 128K helps the middle: mean gain > 0 at depths 25 and 50.
  3. No harm at the ends: at 64K and 128K, mean change >= -10 points at depths 0, 75 and 100.
  4. No harm on LongBench: no task whose paired 95% CI lies entirely below zero with a mean
     change of -2 points or worse.
Any missing input makes the verdict "INCOMPLETE" (never "CONFIRMED").

  python ~/reattention-v2/scripts/phase5_verdict.py --fix f3 --niah64 A.json --niah128 B.json \
      --lb C.json D.json --out ~/v2_runs/phase5_verdict_f3.json
"""
import argparse
import json
import re
import sys

MIDDLE, ENDS = ("25", "50"), ("0", "75", "100")


def depth_diffs(paired_file):
    d = json.load(open(paired_file))
    out = {}
    for abbr, v in d["paired_diff"].items():
        m = re.search(r"Depth(\d+)_", abbr)
        if m:
            out[m.group(1)] = dict(diff=v["diff"], ci95=v["ci95"], n=d["datasets"][abbr]["n"])
    return out


def check_niah(diffs, middle_min, strict):
    res = {}
    for dep in MIDDLE:
        x = diffs.get(dep)
        res[f"middle_{dep}"] = x is not None and (x["diff"] >= middle_min if not strict else x["diff"] > middle_min)
    for dep in ENDS:
        x = diffs.get(dep)
        res[f"end_{dep}"] = x is not None and x["diff"] >= -10.0
    return res


def check_lb(files):
    rows, ok = {}, True
    for f in files:
        d = json.load(open(f))
        for task, v in d["paired_diff"].items():
            harm = v["ci95"][1] < 0 and v["diff"] <= -2.0
            rows[task] = dict(diff=v["diff"], ci95=v["ci95"], harm=harm)
            ok &= not harm
    return ok, rows


def verdict(fix, niah64=None, niah128=None, lb=None):
    out = dict(fix=fix, criteria="fixed 5 Dec 2026; see script docstring", checks={}, detail={})
    complete = True
    if niah64:
        d = depth_diffs(niah64)
        out["detail"]["niah64"] = d
        out["checks"]["niah64"] = check_niah(d, 15.0, strict=False)
    else:
        complete = False
    if niah128:
        d = depth_diffs(niah128)
        out["detail"]["niah128"] = d
        out["checks"]["niah128"] = check_niah(d, 0.0, strict=True)
    else:
        complete = False
    if lb:
        ok, rows = check_lb(lb)
        out["detail"]["longbench"] = rows
        out["checks"]["longbench_no_harm"] = ok
    else:
        complete = False
    flat = []
    for v in out["checks"].values():
        flat += list(v.values()) if isinstance(v, dict) else [v]
    if not all(flat):
        out["verdict"] = "NOT CONFIRMED"
    else:
        out["verdict"] = "CONFIRMED" if complete else "INCOMPLETE"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fix", required=True)
    ap.add_argument("--niah64")
    ap.add_argument("--niah128")
    ap.add_argument("--lb", nargs="*")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    v = verdict(a.fix, a.niah64, a.niah128, a.lb)
    json.dump(v, open(a.out, "w"), indent=1)
    print(json.dumps(v["checks"], indent=1))
    print(f"{a.fix}: {v['verdict']}")


if __name__ == "__main__":
    sys.exit(main())
