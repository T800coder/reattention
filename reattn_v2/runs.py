"""Every v2 run, declared once. Configs are generated from this by scripts/make_configs.py.

Bases are July configs on Prajna (~/opencompass/eval/):
  eval_reattn_mini.py                 M0, job 270989 (ReAttention, LongBench 4 tasks)
  eval_reattn_mini_fullattn_ntk8.py   B1, job 271315 (full attention + Dynamic NTK x8)
  eval_reattn_niah_phase2_64k.py      NIAH 64K grid, job 271582
"""

from __future__ import annotations

from .derive import Run

LB = "from opencompass.configs.datasets.longbench.longbench{d}.longbench_{d}_gen import LongBench_{d}_datasets"

OLD4 = ["hotpotqa", "2wikimqa", "narrativeqa", "passage_retrieval_en"]
NEW4 = ["multifieldqa_en", "qasper", "trec", "gov_report"]   # rest of CoPMix Table 1's six tasks + TREC, GovReport

M0_BASE = "eval_reattn_mini.py"
B1_BASE = "eval_reattn_mini_fullattn_ntk8.py"
NIAH64_BASE = "eval_reattn_niah_phase2_64k.py"

NIAH_N30 = ("from opencompass.configs.datasets.needlebench.needlebench.needlebench_single_v2_64k_d25d50_n30 "
            "import needlebench_en_datasets as v2_niah64k_d25d50_n30")

LLAMA3 = "/home/rethinkingai-self/24b0400/models/Meta-Llama-3-8B-Instruct"


def lb(tasks):
    return [LB.format(d=t) for t in tasks], "[" + ", ".join(f"*LongBench_{t}_datasets" for t in tasks) + "]"


def _lb_run(name, base, abbr, tasks, phase, **kw):
    imports, expr = lb(tasks)
    return Run(name=name, base=base, abbr=abbr, imports=imports, datasets_expr=expr, phase=phase, **kw)


def _niah_run(name, abbr, phase, **kw):
    return Run(name=name, base=NIAH64_BASE, abbr=abbr, imports=[NIAH_N30],
               datasets_expr="list(v2_niah64k_d25d50_n30)", phase=phase, **kw)


TRUNC = dict(model={"long_bench_cat": 3500}, re_attn={"rope_scaling": None})

RUNS: list[Run] = [
    # Phase 0: reproduction gate and Phase 3 baseline (trials 0-9 = July job 271582)
    _niah_run("p0_m0_niah64k_d25d50_n30", "llama2_7b-v2-m0-niah64k-d25d50-n30", "0",
              note="Reproduces July trials 0-9 at 64K depths 25/50; trials 10-29 are new."),

    # Phase 1: truncation baseline on the July tasks
    _lb_run("p1_b0_trunc3500_old4", B1_BASE, "llama2_7b-v2-b0-trunc3500", OLD4, "1",
            note="B0: B1's config with NTK off and input cut to 3,500 tokens (both ends).", **TRUNC),

    # Phase 2: four new tasks for M0, B0, B1; INT8 cache (M1) on the July tasks
    _lb_run("p2_m0_new4", M0_BASE, "llama2_7b-v2-m0-reattn", NEW4, "2"),
    _lb_run("p2_b0_trunc3500_new4", B1_BASE, "llama2_7b-v2-b0-trunc3500", NEW4, "2", **TRUNC),
    _lb_run("p2_b1_ntk8_new4", B1_BASE, "llama2_7b-v2-b1-ntk8", NEW4, "2"),
    _lb_run("p2_m1_int8_old4", M0_BASE, "llama2_7b-v2-m1-int8", OLD4, "2",
            model_class="ReAttentionCausalLMInt8",
            note="M1: M0's config on the INT8-cache package. Paired against July job 270989."),

    # Phase 3: middle-of-document screen, 64K, depths 25/50, 30 trials, paired with p0
    _niah_run("p3_f1_relevance", "llama2_7b-v2-f1-relevance", "3", re_attn={"span_order": "relevance"},
              note="F1: most-voted selected spans placed last, next to the local window."),
    _niah_run("p3_f2_clip31", "llama2_7b-v2-f2-clip31", "3", re_attn={"recall_clip": 31, "local_size": 3072},
              note="F2: half the selected spans; freed room to the local window. Scope 32+31*32+3072=4096."),
    _niah_run("p3_f2_clip15", "llama2_7b-v2-f2-clip15", "3", re_attn={"recall_clip": 15, "local_size": 3584},
              note="F2: quarter of the selected spans. Scope 32+15*32+3584=4096."),
    _niah_run("p3_f3_ropemix", "llama2_7b-v2-f3-ropemix", "3", re_attn={"rope_mix": [10000.0, 13000.0]},
              note="F3: CoPMix head-wise RoPE bases 10000 to 13000 (its defaults), applied after selection."),
    _niah_run("p3_t1p2", "llama2_7b-v2-t1p2", "3", re_attn={"attn_temperature": 1.2},
              note="Control: flatter attention (T=1.2). T<1 already tested in July (jobs 273242/273243/273252)."),
]

# Phase 4: LLaMA-3-8B-Instruct, settings copied from the ReAttention authors' own
# eval/eval_reattn_long.py (llama3_8b tags): truncation 7,500; NTK x4 at 31,500;
# ReAttention global 32, mid 4, span 32, local 4096, chunk 512, first_prefill 8192, clip 127.
L3_MODEL = {"path": LLAMA3, "tokenizer_path": LLAMA3}
L3_REATTN = {"global_size": 32, "mid_size": 4, "span_size": 32, "local_size": 4096, "chunk_size": 512,
             "first_prefill": 8192, "recall_clip": 127}
ALL8 = OLD4 + NEW4

RUNS += [
    _lb_run("p4_l3_smoke", M0_BASE, "llama3_8b_inst-v2-smoke", ["hotpotqa"], "4",
            model=L3_MODEL, re_attn=L3_REATTN, native_window=8192,
            dataset_overrides={"reader_cfg.test_range": "[0:10]"},
            note="Smoke test: 10 HotpotQA samples. Read the predictions before any full Phase 4 run."),
    _lb_run("p4_l3_m0_all8", M0_BASE, "llama3_8b_inst-v2-m0-reattn", ALL8, "4",
            model=L3_MODEL, re_attn=L3_REATTN, native_window=8192),
    _lb_run("p4_l3_b0_trunc7500_all8", B1_BASE, "llama3_8b_inst-v2-b0-trunc7500", ALL8, "4",
            model=dict(L3_MODEL, long_bench_cat=7500), re_attn={"rope_scaling": None, "chunk_size": 512},
            native_window=8192),
    _lb_run("p4_l3_b1_ntk4_all8", B1_BASE, "llama3_8b_inst-v2-b1-ntk4", ALL8, "4",
            model=L3_MODEL, re_attn={"rope_scaling": {"type": "dynamic", "factor": 4}, "chunk_size": 512},
            native_window=8192),
    Run(name="p4_l3_m0_niah64k_5depth", base=NIAH64_BASE, abbr="llama3_8b_inst-v2-m0-niah64k", imports=[],
        datasets_expr="list(needlebench_origin_en_datasets)", phase="4",
        model=L3_MODEL, re_attn=L3_REATTN, native_window=8192,
        note="Same 64K 5-depth grid as July job 271582, on LLaMA-3-8B-Instruct."),
]

# Phase 5: confirm the two fixes that passed the Phase 3 screen (F1, F3). Criteria fixed on
# 5 Dec 2026, before any Phase 5 run: see scripts/phase5_verdict.py.
#   64K, all 5 depths, 10 trials, 16-bit: paired with July job 271582 (same seeded trials).
#   128K, all 5 depths, 10 trials, INT8 package (16-bit runs out of memory at 128K): paired with
#     July job 272261, or with p5_m0_int8_niah128k if the INT8 reproduction check fails.
#   LongBench 8 tasks, 16-bit: paired with July job 270989 (first 4) and job 422491 (last 4).
NIAH128_INT8_BASE = "eval_reattn_niah_phase2_128k_int8.py"
F1 = {"span_order": "relevance"}
F3 = {"rope_mix": [10000.0, 13000.0]}


def _niah5(name, abbr, re_attn, note):
    return Run(name=name, base=NIAH64_BASE, abbr=abbr, imports=[], datasets_expr=None, phase="5",
               re_attn=re_attn, note=note)


def _niah128(name, abbr, re_attn, note):
    return Run(name=name, base=NIAH128_INT8_BASE, abbr=abbr, imports=[], datasets_expr=None, phase="5",
               model_class="ReAttentionCausalLMInt8", re_attn=re_attn, note=note)


RUNS += [
    _niah5("p5_f3_niah64k_5depth", "llama2_7b-v2-f3-niah64k-5depth", F3, "F3 on the July 64K grid; pair with 271582."),
    _niah5("p5_f1_niah64k_5depth", "llama2_7b-v2-f1-niah64k-5depth", F1, "F1 on the July 64K grid; pair with 271582."),
    _niah128("p5_f3_int8_niah128k", "llama2_7b-v2-f3-int8-niah128k", F3, "F3 on the July 128K INT8 grid; pair with 272261."),
    _niah128("p5_f1_int8_niah128k", "llama2_7b-v2-f1-int8-niah128k", F1, "F1 on the July 128K INT8 grid; pair with 272261."),
    _niah128("p5_m0_int8_niah128k", "llama2_7b-v2-m0-int8-niah128k", {},
             "Fresh 128K INT8 baseline. Run ONLY if the INT8 128K reproduction check fails."),
    _lb_run("p5_f3_lb_old4", M0_BASE, "llama2_7b-v2-f3-reattn", OLD4, "5", re_attn=F3),
    _lb_run("p5_f3_lb_new4", M0_BASE, "llama2_7b-v2-f3-reattn", NEW4, "5", re_attn=F3),
    _lb_run("p5_f1_lb_old4", M0_BASE, "llama2_7b-v2-f1-reattn", OLD4, "5", re_attn=F1),
    _lb_run("p5_f1_lb_new4", M0_BASE, "llama2_7b-v2-f1-reattn", NEW4, "5", re_attn=F1),
]

BY_NAME = {r.name: r for r in RUNS}
assert len(BY_NAME) == len(RUNS), "duplicate run names"

# SLURM time limits (hours). Margins over estimates scaled from saved July wall times:
# LongBench 4 tasks ReAttention 5:41:04 (270989), NTK baseline 2:21:01 (271315),
# 64K NIAH 50 trials 1:31:41 (271837). Phase 4 has no saved timing, so its limits are wide.
TIME_LIMIT_H = {
    "p0_m0_niah64k_d25d50_n30": 4,
    "p1_b0_trunc3500_old4": 4,
    "p2_m0_new4": 10,
    "p2_b0_trunc3500_new4": 4,
    "p2_b1_ntk8_new4": 6,
    "p2_m1_int8_old4": 10,
    "p3_f1_relevance": 8,
    "p3_f2_clip31": 8,
    "p3_f2_clip15": 8,
    "p3_f3_ropemix": 8,
    "p3_t1p2": 8,
    "p4_l3_smoke": 1,
    "p4_l3_m0_all8": 20,
    "p4_l3_b0_trunc7500_all8": 20,
    "p4_l3_b1_ntk4_all8": 20,
    "p4_l3_m0_niah64k_5depth": 20,
    # Phase 5: July 64K grid ~1.5 h (271837), 128K INT8 grid 5:55:01 (272261),
    # LongBench old4 5:41:04 (270989), new4 7:45:35 (422491)
    "p5_f3_niah64k_5depth": 4,
    "p5_f1_niah64k_5depth": 4,
    "p5_f3_int8_niah128k": 12,
    "p5_f1_int8_niah128k": 12,
    "p5_m0_int8_niah128k": 12,
    "p5_f3_lb_old4": 10,
    "p5_f3_lb_new4": 12,
    "p5_f1_lb_old4": 10,
    "p5_f1_lb_new4": 12,
}
assert set(TIME_LIMIT_H) == set(BY_NAME), "every run needs a time limit"
