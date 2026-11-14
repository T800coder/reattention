# Runbook: Phase 0 and Phase 1 on Prajna

You run every command here yourself. Nothing is submitted until step 6.
Replace `prajna` with however you normally ssh in. Run one job at a time.

Before step 6, get Prof. Desai's go-ahead to use `dgx` time (design doc, section 9).

## 1. Copy this repo to the cluster (Mac terminal)

```
scp -r ~/reattention-project/reattention-v2 prajna:~/
```

## 2. Read-only state check (cluster, login node)

```
bash ~/reattention-v2/scripts/check_cluster_state.sh > ~/v2_state_$(date +%F).txt 2>&1
```

Back on the Mac:

```
mkdir -p ~/reattention-project/reattention-v2/state
scp prajna:~/v2_state_*.txt ~/reattention-project/reattention-v2/state/
```

Then tell Claude it is there. It answers these before anything changes:

- Is the live cache file the INT8 version, and is the pre-INT8 backup present?
- Is the Triton kernel at 128/128/3 (dgx tuning)?
- Is any debug print left in the cache file?
- Does the wrapper load float16 or bfloat16? (decides how July runs are described)
- Are the four new LongBench configs present (multifieldqa_en, qasper, trec, gov_report)?
- Are the July prediction files the profiler reuses still there?

**Stop here if any answer is a surprise.**

## 3. Copy the INT8 cache file and its diff off the cluster

On the cluster:

```
cd ~/opencompass/opencompass/models/re_attention
diff -u cache_utils_v0921.py.bak_before_int8_kv cache_utils_v0921.py > ~/int8_kv_cache.patch
```

On the Mac:

```
mkdir -p ~/reattention-project/reattention-v2/upstream_patched ~/reattention-project/reattention-v2/patches
scp prajna:~/opencompass/opencompass/models/re_attention/cache_utils_v0921.py \
    ~/reattention-project/reattention-v2/upstream_patched/cache_utils_int8.py
scp prajna:~/int8_kv_cache.patch ~/reattention-project/reattention-v2/patches/
```

The 5 INT8 tests in `tests/test_int8_cache.py` then stop skipping.

## 4. Split the code into a 16-bit and an INT8 package (cluster)

Only when `squeue -u $USER` is empty.

```
bash ~/reattention-v2/scripts/setup_two_packages.sh 2>&1 | tee ~/v2_setup_$(date +%F).txt
```

It stops at the first failed check. After it, no job ever swaps a file: 16-bit runs use
`ReAttentionCausalLM`, INT8 runs use `ReAttentionCausalLMInt8`, and the code is committed
on a local git branch `v2-study`. Every job logs that commit and refuses to start if the
model code has uncommitted changes.

## 5. Install the configs (cluster)

```
bash ~/reattention-v2/scripts/install_configs.sh
```

## 6. Phase 0 gate: reproduction run (about 2 GPU-hours, estimate)

```
cd ~ && sbatch ~/reattention-v2/jobs/p0_reproduce_niah64k.sh
```

When it finishes (its SLURM exit may say FAILED from the known summarizer crash; check
that the results files exist), compare trials 0 to 9 with July job 271582:

```
cd ~/opencompass
NEW=$(ls -d outputs/v2_m0_niah64k_d25d50_n30/*/ | tail -1)
OLD=outputs/niah_phase2_64k/20260727_144505
for d in 25 50; do
  python ~/reattention-v2/scripts/compare_predictions.py \
    $NEW/predictions/llama2_7b-v2-m0-niah64k-d25d50-n30/Length64000Depth${d}_origin_en_128k.json \
    $OLD/predictions/llama2_7b-reattn-niah-phase2-64k/Length64000Depth${d}_origin_en_128k.json --first 10
done
python ~/reattention-v2/scripts/score_with_ci.py $NEW --out ~/v2_runs/ci_p0_repro.json
python ~/reattention-v2/scripts/score_with_ci.py $OLD --out ~/v2_runs/ci_271582.json
```

Pass mark, fixed now: on trials 0 to 9, the mean score at each depth is within 5 points of
July's (13.45 at 25%, 52.12 at 50%). Exact wording may differ; July saw small wording
changes between runs of the same code (findings section 8.3). If it fails, stop and
explain the difference before any other job.

## 7. Phase 1 (one at a time)

```
sbatch ~/reattention-v2/jobs/p1_b0_trunc3500_4tasks.sh     # about 2 GPU-hours, estimate
sbatch ~/reattention-v2/jobs/p1_profile.sh                  # about 2 to 3 GPU-hours, estimate
```

Confidence intervals for the July runs need no GPU (login node):

```
cd ~/opencompass
python ~/reattention-v2/scripts/score_with_ci.py outputs/reattn_mini/20260726_132105 --out ~/v2_runs/ci_270989.json
python ~/reattention-v2/scripts/score_with_ci.py outputs/reattn_mini_fullattn_ntk8/20260726_223147 --out ~/v2_runs/ci_271315.json
python ~/reattention-v2/scripts/score_with_ci.py outputs/reattn_mini/20260726_132105 \
    --compare outputs/reattn_mini_fullattn_ntk8/20260726_223147 --out ~/v2_runs/diff_m0_vs_b1.json
```

Each prints `match` when the per-sample mean equals OpenCompass's reported score, and stops otherwise.

## 8. Bring results back (Mac)

```
scp -r prajna:~/v2_runs ~/reattention-project/reattention-v2/results/raw/
```

Then tell Claude. It adds each result to COMPREHENSIVE_FINDINGS.md with its job ID before
the next phase starts.
