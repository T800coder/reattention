# Long-context LLMs without training: ReAttention, an INT8 KV cache, and the middle-of-document problem

Llama-2-7B-chat has a 4,096-token context window. This project runs it on documents of up to
200,000 tokens on one 80 GB A100, with no training, using ReAttention
([Liu et al., ICLR 2025](https://arxiv.org/abs/2407.15176)) plus an INT8 KV cache I wrote to fix
the out-of-memory failure at 128K. It then tests the method properly (baselines, confidence
intervals, 8 LongBench tasks, a second model) and screens three training-free fixes for the
accuracy loss on facts placed in the middle of long documents.

Author: Ishitva Yadav, IIT Bombay. Started as a SURP 2026 project under Prof. Aditya Desai.

## Main findings

Every number has a job ID; details and CIs in [results/README.md](results/README.md).

1. **200K tokens on one GPU.** The 16-bit cache ran out of memory at 128K (78.12 GiB in use).
   The INT8 cache ran 128K and 200K to completion (jobs 272261, 272492).
2. **INT8 costs no accuracy and saves memory.** On 4 LongBench tasks every INT8 vs 16-bit difference is
   within 0.5 points with a CI spanning zero (job 422492). Peak memory fell 27% at 32K and 35% at 64K
   (47% of the memory above the weights; job 422312).
3. **ReAttention does not beat simple truncation on LongBench.** On Llama-2 across 8 tasks, cutting the
   input to 3,500 tokens is ahead on 2 tasks, behind on 1, and level on 5. On LLaMA-3-8B-Instruct,
   full attention with Dynamic NTK x4 is ahead of ReAttention on 4 of 8 tasks and never behind.
4. **The middle-of-document failure has a training-free fix candidate.** At 64K, retrieval at 25% and
   50% depth was 13.4 and 42.4 (30 trials). Head-wise RoPE bases (F3, from CoPMix) raised both by
   about 32 points (CIs exclude zero); ordering selected spans by relevance (F1) passed the pre-set
   +15 mark too. Not yet checked on the full depth grid, at 128K, or on LongBench.

## Status

| Part | State |
| --- | --- |
| 200K context on 1 GPU (INT8 cache) | Measured, July 2026 |
| Reproduction of July results (gate) | Passed, 10/10 identical predictions (job 417958) |
| Truncation baseline, Dynamic NTK baseline | Measured on 8 tasks, two models |
| Confidence intervals and paired tests | Measured for every v2 run and re-scored July runs |
| INT8 on LongBench | Measured (job 422492) |
| Memory and speed at 32K and 64K | Measured (job 422312) |
| INT8 memory at 128K and 200K | Not measured (profiler bug, see results); fix written, not run |
| Fix screen F1, F2, F3 + control | Measured; F1 and F3 pass, F2 and control fail |
| F1 and F3 on full grid, 128K, LongBench | Not run |
| LLaMA-3-8B-Instruct, LongBench and 64K NIAH | Measured (jobs 423486 to 423637) |

## What is in this repo

| Path | What it is |
| --- | --- |
| `patches/int8_kv_cache.patch` | The INT8 KV cache: a diff against upstream ReAttention's `cache_utils_v0921.py` |
| `reattn_v2/config_guard.py` | Refuses configs whose attention scope exceeds the native window, and unknown config keys. Both caused real bugs in July. |
| `reattn_v2/span_order.py` | Fix F1: put the most relevant selected spans next to the question. `position` mode is tested equal to upstream. |
| `reattn_v2/rope_mix.py` | Fix F3: CoPMix head-wise RoPE bases, applied after selection. Equal bases reproduce upstream. |
| `reattn_v2/stats.py` | Bootstrap confidence intervals and paired differences |
| `reattn_v2/runs.py` | Every run in the study, declared once |
| `reattn_v2/derive.py` | Builds each run's config from its July config by appending declared overrides only |
| `scripts/score_with_ci.py` | Per-sample scores from a finished OpenCompass run, checked against the reported score |
| `scripts/profile_memory_speed.py` | Peak memory and prefill speed on a saved July prompt |
| `scripts/patch_fixes.py` | Adds F1 and F3 to the cluster code, off by default |
| `scripts/screen_verdict.py` | Fix-screen pass/fail against the mark fixed before running |
| `scripts/build_results.py` | Results tables from scoring files only |
| `scripts/*.sh` | Cluster state check, package setup, job preamble, config install |
| `jobs/` | SLURM jobs: one generic eval job, profile and gate jobs |
| `results/` | Results, raw scoring files and per-job manifests |
| `writeup/writeup.md` | Two-page write-up |
| `RUNBOOK.md` | Every cluster step, in order |
| `tests/` | CPU tests |

## Tests

```
pip install torch numpy pytest
python -m pytest
UPSTREAM_REATTENTION=/path/to/ReAttention/re_attention python -m pytest   # also checks against upstream
```

With upstream ReAttention cloned, all 124 tests pass.

## Credits and licence

Builds on [OpenMOSS/ReAttention](https://github.com/OpenMOSS/ReAttention) (MIT, Copyright
2024 OpenMOSS) and [OpenCompass](https://github.com/open-compass/opencompass). Fix F3 follows the
head-wise RoPE mixing idea of CoPMix. See NOTICE. This repo's own code is MIT licensed (LICENSE).
No model weights or benchmark data are included.
