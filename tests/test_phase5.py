import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))

import compare_gate  # noqa: E402
import phase5_verdict as V  # noqa: E402
from reattn_v2.config_guard import validate  # noqa: E402
from reattn_v2.runs import BY_NAME, TIME_LIMIT_H  # noqa: E402


def _niah(tmp, name, L, diffs):
    ds = {f"Length{L}Depth{d}_origin_en_128k": {"n": 10} for d in diffs}
    pd = {f"Length{L}Depth{d}_origin_en_128k": {"diff": x, "ci95": [x - 5, x + 5]} for d, x in diffs.items()}
    p = tmp / name
    p.write_text(json.dumps({"datasets": ds, "paired_diff": pd}))
    return str(p)


def _lb(tmp, name, rows):
    p = tmp / name
    p.write_text(json.dumps({"datasets": {}, "paired_diff": {k: {"diff": d, "ci95": ci} for k, (d, ci) in rows.items()}}))
    return str(p)


def test_confirmed(tmp_path):
    n64 = _niah(tmp_path, "a", 64000, {"0": 0, "25": 30, "50": 20, "75": -5, "100": 0})
    n128 = _niah(tmp_path, "b", 128000, {"0": -9, "25": 3, "50": 1, "75": 0, "100": 0})
    lb = _lb(tmp_path, "c", {"LongBench_hotpotqa": (-1.0, [-3, 1]), "LongBench_trec": (-1.5, [-3, -0.1])})
    assert V.verdict("f3", n64, n128, [lb])["verdict"] == "CONFIRMED"


def test_each_criterion_can_fail(tmp_path):
    good64 = {"0": 0, "25": 30, "50": 20, "75": 0, "100": 0}
    good128 = {"0": 0, "25": 3, "50": 1, "75": 0, "100": 0}
    lb_ok = _lb(tmp_path, "ok", {"t": (0.0, [-1, 1])})
    cases = [
        (dict(good64, **{"50": 14.9}), good128, lb_ok),      # 64K middle below +15
        (good64, dict(good128, **{"25": 0.0}), lb_ok),        # 128K middle not above 0
        (dict(good64, **{"100": -10.1}), good128, lb_ok),     # harm at an end
        (good64, good128, _lb(tmp_path, "bad", {"t": (-2.0, [-4, -0.5])})),  # LongBench harm
    ]
    for i, (a, b, lb) in enumerate(cases):
        v = V.verdict("f", _niah(tmp_path, f"x{i}", 64000, a), _niah(tmp_path, f"y{i}", 128000, b), [lb])
        assert v["verdict"] == "NOT CONFIRMED", i


def test_missing_input_is_incomplete(tmp_path):
    n64 = _niah(tmp_path, "a", 64000, {"0": 0, "25": 30, "50": 20, "75": 0, "100": 0})
    assert V.verdict("f3", n64, None, None)["verdict"] == "INCOMPLETE"


def test_gate_compare():
    base = {"prompt_sha256": "p", "cache_file_sha256": "aaaaaaaa1", "runs": [{"output_text": "the answer"}]}
    post = dict(base, cache_file_sha256="bbbbbbbb2")
    assert compare_gate.verdict(base, post)[0]
    assert not compare_gate.verdict(base, dict(post, runs=[{"output_text": "other"}]))[0]
    assert not compare_gate.verdict(base, dict(post, runs=[{}]))[0]


def test_phase5_runs_declared():
    p5 = [n for n in BY_NAME if n.startswith("p5_")]
    assert len(p5) == 9 and all(n in TIME_LIMIT_H for n in p5)
    for n in p5:
        r = BY_NAME[n]
        assert r.phase == "5"
        assert ("rope_mix" in r.re_attn) or ("span_order" in r.re_attn) or n == "p5_m0_int8_niah128k"
        if "int8" in n:
            assert r.model_class == "ReAttentionCausalLMInt8"
    # July corrected scope with each fix still fits the window
    cfg = dict(global_size=32, mid_size=4, span_size=32, local_size=2048, chunk_size=256, first_prefill=4096,
               recall_clip=63, rope_scaling=None, recall_type="qk", pe_original=False, q_cache_len=0,
               recall_option="default", unique_option="group_unique", key_compress_ratio=1, value_compress_ratio=1)
    assert validate(dict(cfg, rope_mix=[10000.0, 13000.0]), 4096) == 4096
    assert validate(dict(cfg, span_order="relevance"), 4096) == 4096
