"""Phase 5 INT8 gate: PASS only if the pre-patch and post-patch runs produced identical text.

  python ~/reattention-v2/scripts/compare_gate.py ~/v2_runs/gate_int8_pre.json ~/v2_runs/gate_int8_post.json
"""
import json
import sys


def verdict(pre, post):
    a, b = pre["runs"][0], post["runs"][0]
    if a.get("oom") or b.get("oom"):
        return False, "a run ran out of memory"
    if pre["prompt_sha256"] != post["prompt_sha256"]:
        return False, "different prompts"
    if a.get("output_text") is None or b.get("output_text") is None:
        return False, "output_text missing (old profiler?)"
    if a["output_text"] != b["output_text"]:
        return False, f"outputs differ:\n pre:  {a['output_text'][:200]!r}\n post: {b['output_text'][:200]!r}"
    return True, f"identical output ({len(a['output_text'])} chars); cache files {pre['cache_file_sha256'][:8]} -> {post['cache_file_sha256'][:8]}"


if __name__ == "__main__":
    ok, msg = verdict(json.load(open(sys.argv[1])), json.load(open(sys.argv[2])))
    print("PASS" if ok else "FAIL", msg)
    sys.exit(0 if ok else 1)
