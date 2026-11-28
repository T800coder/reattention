"""Check a derived config against its July base (run on Prajna, in the reattention env, from ~/opencompass).

Loads both with mmengine and fails if models[0] differs anywhere the run did not declare,
or if the declared re_attn_config changes did not land. Also runs the scope/key guard.

  python ~/reattention-v2/scripts/verify_derived.py p1_b0_trunc3500_old4
  python ~/reattention-v2/scripts/verify_derived.py --all
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from reattn_v2.config_guard import ConfigError, validate  # noqa: E402
from reattn_v2.derive import declared_model_keys  # noqa: E402
from reattn_v2.runs import BY_NAME, RUNS  # noqa: E402


def plain(x):
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, type):
        return f"<class {x.__name__}>"
    return x


def check(run, eval_dir):
    from mmengine.config import Config
    base = Config.fromfile(os.path.join(eval_dir, run.base))
    new = Config.fromfile(os.path.join(eval_dir, run.filename))
    problems = []
    if len(new.models) != 1:
        problems.append(f"expected 1 model, got {len(new.models)}")
    bm, nm = plain(dict(base.models[0])), plain(dict(new.models[0]))
    allowed = declared_model_keys(run)
    for k in sorted(set(bm) | set(nm)):
        if bm.get(k) != nm.get(k) and k not in allowed:
            problems.append(f"undeclared change in models[0][{k!r}]: {bm.get(k)!r} -> {nm.get(k)!r}")
    br, nr = bm.get("re_attn_config", {}), nm.get("re_attn_config", {})
    for k in sorted(set(br) | set(nr)):
        want = run.re_attn[k] if k in run.re_attn else br.get(k)
        if nr.get(k) != want:
            problems.append(f"re_attn_config[{k!r}] is {nr.get(k)!r}, expected {want!r}")
    for k, v in run.model.items():
        if nm.get(k) != plain(v):
            problems.append(f"models[0][{k!r}] is {nm.get(k)!r}, expected {v!r}")
    if run.model_class and nm.get("type") != f"<class {run.model_class}>":
        problems.append(f"model class is {nm.get('type')}, expected {run.model_class}")
    if new.work_dir != run.work_dir:
        problems.append(f"work_dir is {new.work_dir}")
    try:
        scope = validate(dict(new.models[0]["re_attn_config"]), run.native_window)
    except ConfigError as e:
        problems.append(str(e))
        scope = None
    abbrs = [d["abbr"] for d in new.datasets]
    print(f"{run.name}: {len(abbrs)} datasets {abbrs}")
    print(f"   scope={scope}  long_bench_cat={nm.get('long_bench_cat', -1)}  class={nm.get('type')}")
    for p in problems:
        print("   PROBLEM:", p)
    return not problems


ap = argparse.ArgumentParser()
ap.add_argument("names", nargs="*")
ap.add_argument("--all", action="store_true")
ap.add_argument("--eval-dir", default=os.path.expanduser("~/opencompass/eval"))
a = ap.parse_args()
runs = RUNS if a.all else [BY_NAME[n] for n in a.names]
ok = all([check(r, a.eval_dir) for r in runs])
print("ALL OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
