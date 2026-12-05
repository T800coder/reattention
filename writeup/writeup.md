# Running a 4K-token model on 200K-token documents without training: ReAttention on Llama-2-7B-chat

Ishitva Yadav, IIT Bombay. SURP 2026, guide Prof. Aditya Desai.

DRAFT, 28 Nov 2026. Every number below has a job ID. Sections marked PENDING depend on runs
that have not happened yet and contain no numbers.

## Problem

Llama-2-7B-chat attends over at most 4,096 tokens. Feeding it longer documents either cuts the
document or stretches the position encoding (Dynamic NTK), which degrades output. ReAttention
(Liu et al., ICLR 2025) instead keeps attention inside the native window: for every chunk it
scores the whole cached document, picks the most relevant 32-token spans, and attends over
[32 start tokens | 63 selected spans | ~2,000 recent tokens], exactly 4,096 tokens.

## What I built

1. **Integration.** ReAttention inside OpenCompass for Llama-2-7B-chat on IIT Bombay's Prajna
   cluster, with fixes for a package-resolution bug, GPU-specific Triton kernel limits, and a
   config whose attention scope (8,192 tokens) was twice the model's window.
2. **INT8 KV cache.** ReAttention bounds compute but not memory: the full key/value cache is
   kept for scoring. At 128K tokens a 16-bit cache ran out of memory on an 80 GB A100
   (78.12 GiB in use, job 271513). I stored the scoring cache in INT8 and dequantize only the
   ~4K selected tokens, which made 128K and 200K run on one GPU (jobs 272261, 272492).
3. **Middle-of-document diagnosis.** A selection probe and a temperature sweep to locate why
   accuracy collapses for information in the middle of long documents.
4. **v2 study tooling.** A config guard, paired bootstrap scoring, a memory profiler, and two
   training-free fixes (F1 span reordering, F3 head-wise RoPE bases), each tested on CPU to
   reproduce upstream exactly when switched off.

## Results

**Context length.** 200,000 nominal tokens on 1 A100 80 GB, about 49 times the native window
(job 272492, 17 h 32 min for the 50-trial grid). PENDING: peak memory and tokens per second at
32K to 200K, and the measured INT8 memory saving.

**LongBench (200 samples per task, input cut at 31,500 tokens keeping both ends).**

| Method | Job | HotpotQA | 2WikiMQA | NarrativeQA | Passage retr. |
| --- | --- | --- | --- | --- | --- |
| ReAttention | 270989 | 32.25 | 27.81 | 20.08 | 6.00 |
| Full attention + Dynamic NTK x8 | 271315 | 11.53 | 25.64 | 3.15 | 3.62 |

PENDING: confidence intervals, the truncation baseline (cut to 3,500 tokens), four more tasks,
the INT8 cache on LongBench, and LLaMA-3-8B-Instruct.

**Needle in a haystack (score by needle depth, 10 trials per depth).**

| Length | Job | 0% | 25% | 50% | 75% | 100% |
| --- | --- | --- | --- | --- | --- | --- |
| 32K | 271581 | 100 | 42.34 | 90.41 | 90.45 | 100 |
| 64K | 271582 | 100 | 13.45 | 52.12 | 90.43 | 100 |
| 128K (INT8) | 272261 | 90.32 | 23.09 | 32.72 | 80.75 | 100 |
| 200K (INT8) | 272492 | 71.27 | 3.88 | 23.14 | 61.49 | 100 |

The needle at the end of the document is always found; needles a quarter and halfway in
fail more as length grows.

**Why the middle fails.** In all 6 probed trials at 64K (4 failing, 2 passing), the span holding
the needle was selected (job 273061), so selection is not the cause. Sharpening attention
over the selected tokens never helped any depth, and harm grew as T fell (T = 0.9, 0.7, 0.5;
jobs 273242, 273243, 273252). In the probed trials 67 to 91% of selected tokens came from the first quarter of the
document. Working hypothesis: inside the compacted window the needle lands mid-sequence, where
the model itself attends weakly. PENDING: the screen of three fixes (span reordering, fewer
selected spans, head-wise RoPE bases) against a 30-trial baseline, with a +15-point pass mark
fixed before running.

## Limitations

- Four LongBench tasks so far, and no confidence intervals yet.
- The probe analysis covers 6 trials at one length.
- The wrapper loads the model in fp16 regardless of the config's bf16 setting; July runs are
  described as bf16 elsewhere and are being checked.
- Memory is still linear in document length, only halved by INT8.

## Next

PENDING until the v2 runs finish.
