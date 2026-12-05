"""Print a markdown table from a profile job's JSON files (no hand arithmetic).

  python ~/reattention-v2/scripts/summarize_profile.py ~/v2_runs/<job>/profile
"""
import glob
import json
import os
import statistics
import sys

GIB = 1024 ** 3


def med(xs):
    xs = [x for x in xs if x is not None]
    return f"{statistics.median(xs):.2f} ({min(xs):.2f} to {max(xs):.2f}, n={len(xs)})" if xs else "not measured"


def row(path):
    d = json.load(open(path))
    runs = d["runs"]
    name = os.path.basename(path)[:-5]
    if any(r.get("oom") for r in runs):
        r = runs[0]
        return f"| {name} | {d['input_tokens']:,} | OUT OF MEMORY ({r['peak_allocated_bytes'] / GIB:.2f} GiB allocated at failure) | | | | {d.get('alloc_conf')} |"
    peak = max(r["peak_allocated_bytes"] for r in runs) / GIB
    pre = med([r.get("prefill_tok_per_s") for r in runs])
    dec = med([(r.get("step_timing") or {}).get("decode_tok_per_s_steps") for r in runs])
    rep = sum(bool(r.get("reproduces_saved_prediction")) for r in runs)
    return f"| {name} | {d['input_tokens']:,} | {peak:.2f} GiB | {pre} | {dec} | {rep}/{len(runs)} | {d.get('alloc_conf')} |"


if __name__ == "__main__":
    print("| Run | Input tokens | Peak allocated | Prefill tok/s median (range) | Decode tok/s median (range) | Reproduces saved prediction | Allocator setting |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for p in sorted(glob.glob(os.path.join(sys.argv[1], "*.json"))):
        print(row(p))
