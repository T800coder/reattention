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
the native window (job 272492). Peak memory with the INT8 cache: 22.06 GiB at 32K, 31.64 at 64K, 50.76
at 128K and 72.60 at 200K; the 16-bit cache needs 30.15 and 48.17 GiB at 32K and 64K and runs out of
memory at 128K (job 424338). INT8 removes about 47% of the memory above the 12.55 GiB of weights. It
makes prefill faster (1,229 vs 992 tok/s at 32K, 866 vs 481 at 64K) and decode 27 to 28% slower
(5.93 vs 8.13 tok/s at 32K), since selected tokens are dequantized every step. On LongBench, INT8 vs
16-bit differs by at most 0.5 points per task with every CI spanning zero (job 422492).

**LongBench, Llama-2-7B-chat, 8 tasks, 200 samples each** (paired difference vs ReAttention, 95% CI):

| Task | Truncate to 3,500 | Dynamic NTK x8 |
| --- | --- | --- |
| HotpotQA | +1.6 [-3.5, +6.6] | -20.7 [-26.8, -14.9] |
| NarrativeQA | -3.4 [-6.8, -0.1] | -16.9 [-21.3, -12.7] |
| Passage retrieval | +5.5 [+0.5, +11.0] | -2.4 [-5.0, +0.1] |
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

**Confirmation** (rules fixed before running: 64K middle gain at least +15, 128K middle gain above 0,
no end depth down more than 10, no LongBench task reliably worse by 2 or more; 10 trials per depth,
paired with the July runs):

| | 64K, depth 0 / 25 / 50 / 75 / 100% | 128K INT8, depth 0 / 25 / 50 / 75 / 100% | LongBench | Verdict |
| --- | --- | --- | --- | --- |
| Baseline (271582, 272261) | 100 / 13.5 / 52.1 / 90.4 / 100 | 90.3 / 23.1 / 32.7 / 80.8 / 100 | | |
| F3 | 100 / **51.9** / **71.2** / 90.4 / 100 | **100** / **33.1** / **71.2** / 71.2 / 100 | no task worse | **confirmed** |
| F1 | **23.2** / 71.2 / 71.2 / 90.3 / 100 | **22.9** / 61.7 / 80.8 / 61.6 / 100 | no task worse | not confirmed |

(Jobs 424441 to 425510.) F1 gained most in the middle but broke the start of the document, likely because ordering spans
by relevance separates the text just after the opening block from that block. F3 helped at every middle depth
at both lengths without breaking either end; its 128K depth-75% fell 9.5 points, inside the pre-set
limit. On 8 LongBench tasks F3 moved scores between -1.6 and +2.2 points, with only GovReport reliably
different (+1.0). Both fixes act on how the selected text is positioned, not on what is selected, which
fits the probe: the needle is retrieved but sits mid-view where the model attends weakly. The 2-depth
screen alone would have favoured F1; only the full-grid confirmation separated them.

## Limitations

- Confirmation used 10 trials per depth; several CIs are wide (F3 at 64K, depth 50%: +19.1 [-19.3, +57.4]).
- F3 was confirmed on Llama-2 only; not tested on LLaMA-3.
- Memory still grows linearly with document length; INT8 roughly halves the cache and slows decode.
- NIAH is synthetic: one out-of-place sentence in unrelated text.
- The July runs were fp16, not bf16 as first recorded (the wrapper hard-codes fp16).

## Takeaway

Training-free context extension to 200K on one GPU works mechanically, and an INT8 cache makes it fit
(72.60 GiB at 200K) at no accuracy cost. On standard long-document QA, ReAttention does not beat
truncation, and on a stronger model it loses to Dynamic NTK. Its weak spot is the middle of the
document, and a zero-cost change to positional bases (F3) recovers much of it at 64K and 128K without
hurting the ends or LongBench, confirmed under rules fixed before the runs.
