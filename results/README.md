# Results

Rule: every number here has a job ID. "Not measured" means not measured.
July numbers are copied from COMPREHENSIVE_FINDINGS.md.

## LongBench, Llama-2-7B-chat, 200 samples per task

Input cut at 31,500 tokens (both ends kept) unless noted. QA tasks: QA-F1. Passage retrieval: accuracy.

| Method | Job | HotpotQA | 2WikiMQA | NarrativeQA | Passage retr. |
| --- | --- | --- | --- | --- | --- |
| M0 ReAttention, 16-bit cache | 270989 | 32.25 | 27.81 | 20.08 | 6.00 |
| B1 Full attention + Dynamic NTK x8 | 271315 | 11.53 | 25.64 | 3.15 | 3.62 |
| B0 Full attention, cut to 3,500 | not run | | | | |
| M1 ReAttention, INT8 cache | not run | | | | |

Confidence intervals: not computed yet (scripts/score_with_ci.py).

Published reference for B0: CoPMix (CPAL 2026), Table 1, Llama-2-7B-Chat with
both-ends truncation to its window: HotpotQA 30.57, 2WikiMQA 27.08. Their prompts use the
chat template; these runs do not (chat_enable=False, as in July), so a gap of a few points
would not by itself mean an error.

## Needle in a haystack, score by depth

10 trials per depth in every July run.

| Length | Cache | Job | 0% | 25% | 50% | 75% | 100% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 32K | 16-bit | 271581 | 100 | 42.34 | 90.41 | 90.45 | 100 |
| 64K | 16-bit | 271582 | 100 | 13.45 | 52.12 | 90.43 | 100 |
| 64K | INT8 | 271837 | 100 | 13.53 | 52.05 | 71.38 | 100 |
| 128K | INT8 | 272261 | 90.32 | 23.09 | 32.72 | 80.75 | 100 |
| 200K | INT8 | 272492 | 71.27 | 3.88 | 23.14 | 61.49 | 100 |

## Memory and speed

Not measured. Known: the 16-bit cache ran out of memory at 128K with 78.12 GiB in use
(job 271513). Wall times of full 50-trial grids: 64K INT8 1:31:41, 128K INT8 5:55:01,
200K INT8 17:32:04.

## Precision note

The upstream wrapper loads Llama with `torch_dtype=torch.float16` hard-coded and does not
pass the config's `torch_dtype=torch.bfloat16`. Unless the cluster copy was changed, July
runs were fp16, not bf16. To be confirmed by scripts/check_cluster_state.sh and by the
profiler, which records the loaded dtype.
