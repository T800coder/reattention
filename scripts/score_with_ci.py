"""Per-sample scores and 95% bootstrap CIs from a finished OpenCompass run.

It re-scores each saved prediction one at a time with OpenCompass's own
evaluator and postprocessors (read from the run's dumped config), then checks
that the mean of the per-sample scores equals the score OpenCompass reported.
If the two differ by more than 0.01, it stops: the CI would not describe the
reported number.

Usage (on Prajna, in the reattention conda env, from ~/opencompass):
  python ~/reattention-v2/scripts/score_with_ci.py outputs/reattn_mini/20260726_132105 \
      --out ~/v2_runs/ci_270989.json
  # paired comparison, same datasets in both runs:
  python ~/reattention-v2/scripts/score_with_ci.py RUN_A --compare RUN_B --out diff.json
"""

from __future__ import annotations

import argparse
import glob
import inspect
import json
import os
import re
import sys

from reattn_v2.stats import bootstrap_ci, paired_diff_ci


def load_run(run_dir):
    from mmengine.config import Config
    cfgs = sorted(glob.glob(os.path.join(run_dir, "configs", "*.py")))
    if not cfgs:
        sys.exit(f"no dumped config in {run_dir}/configs")
    cfg = Config.fromfile(cfgs[-1])
    if len(cfg.models) != 1:
        sys.exit("expected exactly one model per run")
    return cfg, cfg.models[0]["abbr"]


def load_predictions(run_dir, model_abbr, ds_abbr):
    base = os.path.join(run_dir, "predictions", model_abbr)
    whole = os.path.join(base, f"{ds_abbr}.json")
    if os.path.exists(whole):
        parts = [whole]
    else:
        parts = sorted(glob.glob(os.path.join(base, f"{ds_abbr}_*.json")),
                       key=lambda p: int(re.search(r"_(\d+)\.json$", p).group(1)))
    if not parts:
        return None
    rows = []
    for p in parts:
        d = json.load(open(p))
        rows += [d[k] for k in sorted(d, key=int)]
    return rows


def reported_score(run_dir, model_abbr, ds_abbr):
    p = os.path.join(run_dir, "results", model_abbr, f"{ds_abbr}.json")
    if not os.path.exists(p):
        return None
    r = json.load(open(p))
    for key in ("score", "accuracy"):
        if key in r:
            return float(r[key])
    return None


def build_scorer(eval_cfg):
    from opencompass.registry import ICL_EVALUATORS, TEXT_POSTPROCESSORS
    evaluator = ICL_EVALUATORS.build(eval_cfg["evaluator"])

    def post(cfg_key):
        if cfg_key not in eval_cfg:
            return lambda s: s
        c = dict(eval_cfg[cfg_key])
        proc = c.pop("type")
        if isinstance(proc, str):
            proc = TEXT_POSTPROCESSORS.get(proc)
        return lambda s: proc(s, **c)

    return evaluator, post("pred_postprocessor"), post("dataset_postprocessor")


def per_sample(rows, eval_cfg):
    evaluator, pred_post, gold_post = build_scorer(eval_cfg)
    params = inspect.signature(evaluator.score).parameters
    out = []
    for r in rows:
        # NeedleBenchOriginEvaluator.score names its gold argument `gold`; most others use `references`.
        gold_key = "gold" if "gold" in params and "references" not in params else "references"
        kwargs = {"predictions": [pred_post(r["prediction"])], gold_key: [gold_post(r["gold"])]}
        if "test_set" in params:
            kwargs["test_set"] = None
        res = evaluator.score(**kwargs)
        key = "score" if "score" in res else "accuracy"
        out.append(float(res[key]))
    return out


def score_run(run_dir):
    cfg, model_abbr = load_run(run_dir)
    table = {}
    for ds in cfg.datasets:
        rows = load_predictions(run_dir, model_abbr, ds["abbr"])
        if rows is None:
            continue
        scores = per_sample(rows, ds["eval_cfg"])
        mean, lo, hi = bootstrap_ci(scores)
        rep = reported_score(run_dir, model_abbr, ds["abbr"])
        check = "no reported score" if rep is None else ("match" if abs(rep - mean) <= 0.01 else "MISMATCH")
        table[ds["abbr"]] = dict(n=len(scores), mean=mean, ci95=[lo, hi], reported=rep, check=check,
                                 scores=scores, golds=[r["gold"] for r in rows])
        print(f"{ds['abbr']:<40} n={len(scores):>4}  {mean:7.2f}  [{lo:6.2f}, {hi:6.2f}]  reported={rep}  {check}")
        if check == "MISMATCH":
            sys.exit(f"per-sample mean {mean:.4f} != reported {rep:.4f} for {ds['abbr']}; do not use these CIs")
    return model_abbr, table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--compare", help="second run dir for a paired difference (run_dir minus compare)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    abbr_a, a = score_run(args.run_dir)
    result = {"run": args.run_dir, "model": abbr_a, "datasets": a}
    if args.compare:
        abbr_b, b = score_run(args.compare)
        diffs = {}
        for ds in sorted(set(a) & set(b)):
            if a[ds]["golds"] != b[ds]["golds"]:
                sys.exit(f"{ds}: samples are not the same in both runs; no paired comparison")
            m, lo, hi = paired_diff_ci(a[ds]["scores"], b[ds]["scores"])
            diffs[ds] = dict(diff=m, ci95=[lo, hi])
            print(f"{ds:<40} {abbr_a} minus {abbr_b}: {m:+7.2f}  [{lo:+6.2f}, {hi:+6.2f}]")
        result.update(compare_run=args.compare, compare_model=abbr_b, paired_diff=diffs)
    for t in result["datasets"].values():
        t.pop("golds")
    json.dump(result, open(args.out, "w"), indent=1)
    print("written", args.out)


if __name__ == "__main__":
    main()
