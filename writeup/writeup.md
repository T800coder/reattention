# Running a 4K-token model on 200K-token documents without training

Ishitva Yadav, IIT Bombay. Started as a SURP 2026 project under Prof. Aditya Desai. December 2026.

Every number has a job ID; per-sample scores and CIs are in `results/`. "Not measured" means not measured.

## Problem

Llama-2-7B-chat attends over at most 4,096 tokens. Longer documents are either cut, or the
position encoding is stretched (Dynamic NTK), which degrades output. ReAttention (Liu et al.,
ICLR 2025) keeps attention inside the native window instead: for each chunk it scores the whole
cached document, picks the most relevant 32-token spans, and attends over
[32 start tokens | 63 selected spans | 2,048 recent tokens], exactly 4,096 tokens, with positions
renumbered from zero. The questions were: how far can this go on one GPU, is it better than the
simple alternatives, and why does it miss facts in the middle of long documents?

## What I built

1. **Integration** of ReAttention into OpenCompass for Llama-2-7B-chat on IIT Bombay's Prajna
   cluster, fixing a package-resolution bug, GPU-specific Triton kernel limits, and a config whose
   attention scope (8,192) was twice the model's window. A config guard now refuses that class of error.
2. **INT8 KV cache.** ReAttention bounds compute but not memory, since the full key/value cache is
   kept for scoring. At 128K a 16-bit cache ran out of memory (78.12 GiB in use, job 271513). I store
   the cache in INT8 and dequantize only the selected tokens; 128K and 200K then ran on one A100
   (jobs 272261, 272492).
3. **An evaluation harness built to be checked:** every run's config is derived from a July config
   plus declared overrides only; each job records code commits and file hashes; per-sample rescoring
   must match OpenCompass's score; bootstrap CIs and paired tests on every comparison; pass marks
   fixed before running. A reproduction gate (job 417958) matched July predictions 10/10.
4. **Three training-free fixes** for the middle-of-document failure, each tested on CPU to equal
   upstream exactly when switched off: F1 order selected spans by relevance instead of position,
   F2 select fewer spans with a longer local window, F3 head-wise RoPE bases from 10,000 to 13,000
   (after CoPMix).

## Results

**Context and memory.** 200,000 nominal tokens (227,374 real) on one 80 GB A100, about 55 times
the native window (job 272492). At 32K and 64K the INT8 cache cut peak memory from 30.13 to 21.94 GiB
and from 48.16 to 31.51 GiB, removing 47% of the memory above the 12.55 GiB of weights, and prefill
was faster (1,476 vs 981 and 876 vs 375 tok/s; job 422312). INT8 memory at 128K and 200K: not measured
(a profiler bug; see Limitations). On LongBench, INT8 vs 16-bit differs by at most 0.5 points per
task with every CI spanning zero (job 422492).

**LongBench, Llama-2-7B-chat, 8 tasks, 200 samples each** (paired difference vs ReAttention, 95% CI):

| Task | Truncate to 3,500 | Dynamic NTK x8 |
| --- | --- | --- |
| HotpotQA | +1.6 [-3.5, +6.6] | -20.7 |
| NarrativeQA | -3.4 [-6.8, -0.1] | -16.9 |
| Passage retrieval | +5.5 [+0.5, +11.0] | -2.4 |
| MultiFieldQA | +9.2 [+4.7, +14.0] | +7.3 [+2.3, +12.4] |
| Qasper | -0.9 [-3.9, +2.1] | +5.3 [+1.9, +8.8] |
| TREC | -1.5 [-5.0, +2.0] | -5.5 [-10.5, -0.5] |

(2WikiMQA and GovReport: within 2.2 points of ReAttention for both baselines.) ReAttention clearly beats
stretched positions on multi-hop and narrative QA, but it does **not** beat cutting the document
to the window: truncation is ahead on 2 tasks, behind on 1, level on 5. On **LLaMA-3-8B-Instruct**
with the authors' own settings, ReAttention is level with truncation to 7,500 tokens, and Dynamic
NTK x4 beats it on 4 of 8 tasks (passage retrieval by 21.9 points) and is never behind
(jobs 423486, 423487, 423488).

**Needle in a haystack** (score by needle depth, Llama-2, 10 trials):

| Length | 0% | 25% | 50% | 75% | 100% |
| --- | --- | --- | --- | --- | --- |
| 32K | 100 | 42.3 | 90.4 | 90.5 | 100 |
| 64K | 100 | 13.5 | 52.1 | 90.4 | 100 |
| 128K (INT8) | 90.3 | 23.1 | 32.7 | 80.8 | 100 |
| 200K (INT8) | 71.3 | 3.9 | 23.1 | 61.5 | 100 |

The end of the document is always found; the middle fails more as length grows. A July probe
showed the needle's span *was* selected in all 6 probed trials, so selection is not the cause;
lowering attention temperature only hurt. LLaMA-3 at 64K scores 100/100/71/81/100 (job 423637).

**Fix screen** (64K, depths 25% and 50%, 30 trials, paired against job 417958 with 13.4 and 42.4;
pass mark +15 at both depths, fixed beforehand):

| Fix | 25% | 50% | Verdict |
| --- | --- | --- | --- |
| F3 head-wise RoPE bases | 45.5 (+32.1 [+16.1, +48.1]) | 74.4 (+32.0 [+12.9, +51.2]) | pass |
| F1 relevance order | 71.1 (+57.7 [+38.5, +76.8]) | 58.5 (+16.1 [-3.1, +35.2]) | pass |
| F2 fewer spans | 10.3 (-3.1) | 7.2 (-35.2) | fail |
| Control, temperature 1.2 | 4.0 (-9.4) | 4.2 (-38.2) | fail |

Both passing fixes act on *where* the selected text sits in the compacted window, not on *what*
is selected, which fits the probe: the needle is retrieved but lands mid-sequence where the model
attends weakly. F3 is the stronger result, with CIs excluding zero at both depths.

## Limitations

- F1 and F3 are screened only at 64K on two depths. Full 5-depth grid, 128K, and LongBench: not run,
  so they may cost accuracy elsewhere.
- INT8 memory at 128K and 200K was not measured: the profiler initialised CUDA before the INT8 module
  set its allocator option, and ran out of memory with about 28.7 GiB reserved but unused. A fixed job is written.
- Decode speed was too noisy across repeats to report.
- NIAH uses 10 trials per depth except the 30-trial screen; 64K CIs are wide.
- Memory still grows linearly with document length; INT8 only roughly halves the cache.
- The July runs were fp16, not bf16 as first recorded (the wrapper hard-codes fp16).

## Takeaway

Training-free context extension to 200K on one GPU works mechanically, and an INT8 cache makes it
affordable at no accuracy cost. But on standard long-document QA, ReAttention does not beat
truncation, and on a stronger model it loses to Dynamic NTK. Its weak spot is the middle of the
document, and a zero-cost change to positional bases recovers about 32 points there. Next: confirm
F3 on the full grid, 128K and LongBench.
