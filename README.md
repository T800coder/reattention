# ReAttention on Llama-2-7B-chat: 200K-token context without training

Llama-2-7B-chat has a 4,096-token context window. This project runs it on documents of up
to 200,000 tokens on one 80 GB A100, with no training, using ReAttention
([Liu et al., ICLR 2025](https://arxiv.org/abs/2407.15176)) plus an INT8 KV-cache patch
that fixes the out-of-memory failure at 128K. It then studies where accuracy is lost: in
the middle of long documents.

Author: Ishitva Yadav, IIT Bombay. Started as a SURP 2026 project under Prof. Aditya Desai.

## Status

| Part | State |
| --- | --- |
| 200K context on 1 GPU (INT8 cache) | Measured, July 2026 (job 272492) |
| LongBench, 4 tasks vs Dynamic NTK | Measured, July 2026 (jobs 270989, 271315) |
| Truncation baseline (B0) | Config ready, not run |
| Memory and speed profile | Script ready, not run |
| Confidence intervals | Script ready, not run |
| 4 more LongBench tasks, INT8 on LongBench | Configs ready, not run |
| Middle-of-document fixes F1, F2, F3 | Implemented and tested on CPU; not run |
| LLaMA-3-8B-Instruct | Configs ready (authors' own settings), not run |

Every number in [results/](results/) comes from a saved job ID. Anything not yet run says so.

## What is in this repo

| Path | What it is |
| --- | --- |
| `reattn_v2/config_guard.py` | Refuses configs whose attention scope exceeds the native window, and unknown config keys. Both caused real bugs in July. |
| `reattn_v2/span_order.py` | Fix F1: put the most relevant selected spans next to the question. `position` mode is tested equal to upstream. |
| `reattn_v2/rope_mix.py` | Fix F3: CoPMix head-wise RoPE bases, applied after selection. Equal bases reproduce upstream. |
| `reattn_v2/stats.py` | Bootstrap confidence intervals, paired differences |
| `reattn_v2/runs.py` | Every run in the study, declared once |
| `reattn_v2/derive.py` | Builds each run's config from its July config by appending declared overrides only |
| `scripts/score_with_ci.py` | Per-sample scores from a finished OpenCompass run, checked against the reported score |
| `scripts/profile_memory_speed.py` | Peak memory, prefill and decode speed on a saved July prompt |
| `scripts/patch_fixes.py` | Adds F1 and F3 to the cluster code, off by default |
| `scripts/screen_verdict.py` | Phase 3 pass/fail against the mark fixed before running |
| `scripts/build_results.py` | Results tables from scoring files only |
| `scripts/*.sh` | Cluster state check, package setup, job preamble, config install |
| `configs/` | NIAH dataset config; generated eval configs land in `configs/generated/` |
| `jobs/` | One generic SLURM job, a submit script that allows one job at a time, profile and gate jobs |
| `writeup/draft.md` | Two-page write-up, measured numbers only |
| `tests/` | CPU tests; run with `python -m pytest` |

The INT8 patch itself lives in the patched `cache_utils_v0921.py` on the cluster. It is
added here as a diff against upstream once copied off the cluster (see RUNBOOK.md).

## Tests

```
pip install torch numpy pytest
python -m pytest
UPSTREAM_REATTENTION=/path/to/ReAttention/re_attention python -m pytest   # also checks against upstream
```

## Credits and licence

Builds on [OpenMOSS/ReAttention](https://github.com/OpenMOSS/ReAttention) (MIT, Copyright
2024 OpenMOSS) and [OpenCompass](https://github.com/open-compass/opencompass). See NOTICE.
This repo's own code is MIT licensed (LICENSE). No model weights or benchmark data are included.
