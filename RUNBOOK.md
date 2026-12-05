# Runbook: every cluster step, in order

You run every command here yourself, one job at a time. `jobs/submit.sh` refuses to submit
while any of your jobs is queued or running. Replace `prajna` with however you normally ssh in.

Get Prof. Desai's go-ahead for `dgx` time before step 6.

GPU-hours below are estimates scaled from saved July wall times, not measurements.

## Setup (no GPU)

**1. Copy the repo to the cluster (Mac terminal)**

```
scp -r ~/reattention-project/reattention-v2 prajna:~/
```

**2. Read-only state check (cluster, login node)**

```
bash ~/reattention-v2/scripts/check_cluster_state.sh > ~/v2_state_$(date +%F).txt 2>&1
```

On the Mac:

```
mkdir -p ~/reattention-project/reattention-v2/state
scp prajna:~/v2_state_*.txt ~/reattention-project/reattention-v2/state/
```

Check before anything changes:
- live cache file is the INT8 version, and the pre-INT8 backup exists
- Triton kernel at 128/128/3; no debug prints left in the cache file
- model dtype the wrapper really loads (float16 or bfloat16)
- the three July base configs exist and hold the corrected settings (local 2048, clip 63)
- the four new LongBench configs and the July prediction files exist

**Stop if anything is a surprise.**

**3. Copy the INT8 file and its diff off the cluster**

Cluster:
```
cd ~/opencompass/opencompass/models/re_attention
diff -u cache_utils_v0921.py.bak_before_int8_kv cache_utils_v0921.py > ~/int8_kv_cache.patch
```
Mac:
```
cd ~/reattention-project/reattention-v2 && mkdir -p upstream_patched patches
scp prajna:~/opencompass/opencompass/models/re_attention/cache_utils_v0921.py upstream_patched/cache_utils_int8.py
scp prajna:~/int8_kv_cache.patch patches/
python -m pytest tests/test_int8_cache.py
```

**4. Split 16-bit and INT8 code into two packages (cluster, only with squeue empty)**

```
bash ~/reattention-v2/scripts/setup_two_packages.sh 2>&1 | tee ~/v2_setup_$(date +%F).txt
```

**5. Generate, verify and install the phase 0 and 1 configs**

```
bash ~/reattention-v2/scripts/install_configs.sh 0 1
```

Each config is the July config plus a marked override block. `verify_derived.py` loads both
and refuses any difference the run did not declare. Nothing is committed if it fails.

## Phase 0: reproduction gate (about 2 GPU-hours)

**6.**
```
bash ~/reattention-v2/jobs/submit.sh p0_m0_niah64k_d25d50_n30
```

When done (SLURM may say FAILED from the known summarizer plot crash; check the results exist):

```
cd ~/opencompass
NEW=$(ls -d outputs/v2_p0_m0_niah64k_d25d50_n30/*/ | tail -1)
OLD=outputs/niah_phase2_64k/20260727_144505
for d in 25 50; do
  python ~/reattention-v2/scripts/compare_predictions.py \
    $NEW/predictions/llama2_7b-v2-m0-niah64k-d25d50-n30/Length64000Depth${d}_origin_en_128k.json \
    $OLD/predictions/llama2_7b-reattn-niah-phase2-64k/Length64000Depth${d}_origin_en_128k.json --first 10
done
python ~/reattention-v2/scripts/score_with_ci.py $NEW --out ~/v2_runs/ci_p0.json
python ~/reattention-v2/scripts/score_with_ci.py $OLD --out ~/v2_runs/ci_271582.json
```

Pass mark (fixed 14 Nov): mean of trials 0 to 9 within 5 points of July at each depth
(13.45 at 25%, 52.12 at 50%). If it fails, stop and explain before any other job.

## Phase 1: truncation baseline and profile (about 5 GPU-hours)

```
bash ~/reattention-v2/jobs/submit.sh p1_b0_trunc3500_old4
sbatch ~/reattention-v2/jobs/p1_profile.sh          # only after the previous job finishes
```

No-GPU confidence intervals for July runs (login node, from ~/opencompass):

```
python ~/reattention-v2/scripts/score_with_ci.py outputs/reattn_mini/20260726_132105 --out ~/v2_runs/ci_270989.json
python ~/reattention-v2/scripts/score_with_ci.py outputs/reattn_mini_fullattn_ntk8/20260726_223147 --out ~/v2_runs/ci_271315.json
```

## Phase 2: four more tasks, INT8 on LongBench (about 16 GPU-hours)

```
bash ~/reattention-v2/scripts/install_configs.sh 2
bash ~/reattention-v2/jobs/submit.sh p2_m0_new4
bash ~/reattention-v2/jobs/submit.sh p2_b0_trunc3500_new4
bash ~/reattention-v2/jobs/submit.sh p2_b1_ntk8_new4
bash ~/reattention-v2/jobs/submit.sh p2_m1_int8_old4
```

One at a time; each after the previous finishes. Score each with `score_with_ci.py`.

## Phase 3: middle-of-document screen (about 2 GPU-hours each)

```
bash ~/reattention-v2/scripts/apply_phase3_patches.sh      # adds F1 and F3, both off by default
sbatch ~/reattention-v2/jobs/p3_gate_default_unchanged.sh  # must print "reproduces_saved_prediction": true
bash ~/reattention-v2/scripts/install_configs.sh 3
bash ~/reattention-v2/jobs/submit.sh p3_f2_clip31
bash ~/reattention-v2/jobs/submit.sh p3_f1_relevance
bash ~/reattention-v2/jobs/submit.sh p3_f3_ropemix
bash ~/reattention-v2/jobs/submit.sh p3_t1p2
# optional: p3_f2_clip15
```

Verdict (pass mark fixed 14 Nov: +15 points at both depths 25 and 50 over the p0 baseline):

```
python ~/reattention-v2/scripts/screen_verdict.py --baseline $NEW \
   --fix f2_31=outputs/v2_p3_f2_clip31/<ts> f1=outputs/v2_p3_f1_relevance/<ts> \
         f3=outputs/v2_p3_f3_ropemix/<ts> t12=outputs/v2_p3_t1p2/<ts> \
   --out ~/v2_runs/screen_verdict.json
```

A fix that passes then gets the full 5-depth grid at 64K and 128K, and LongBench. If none
passes, Phase 3 ends with a negative result.

## Phase 4: LLaMA-3-8B-Instruct (about 20 GPU-hours, least certain)

```
bash ~/reattention-v2/scripts/download_llama3.sh     # needs your HF token in your own shell
bash ~/reattention-v2/scripts/install_configs.sh 4
bash ~/reattention-v2/jobs/submit.sh p4_l3_smoke     # 10 samples; read the predictions first
```

Only if the smoke test's predictions are sensible text:

```
bash ~/reattention-v2/jobs/submit.sh p4_l3_b0_trunc7500_all8
bash ~/reattention-v2/jobs/submit.sh p4_l3_b1_ntk4_all8
bash ~/reattention-v2/jobs/submit.sh p4_l3_m0_all8
bash ~/reattention-v2/jobs/submit.sh p4_l3_m0_niah64k_5depth
```

## After every job (Mac)

```
scp -r prajna:~/v2_runs ~/reattention-project/reattention-v2/results/raw/
```

Add the result to the findings log with its job ID before the next job.

## Phase 5: confirm the fixes that passed (F3 first, then F1)

Criteria fixed on 5 Dec 2026, before any Phase 5 run: `scripts/phase5_verdict.py`.

```
sbatch ~/reattention-v2/jobs/p5_profile.sh                 # alone; INT8 128K/200K memory, decode speed, 128K reproduction check
sbatch ~/reattention-v2/jobs/p5_gate_int8.sh pre           # alone, BEFORE patching the INT8 package
bash ~/reattention-v2/scripts/apply_phase5_int8_patches.sh  # F1 and F3 into the INT8 package, off by default
sbatch ~/reattention-v2/jobs/p5_gate_int8.sh post          # alone
python ~/reattention-v2/scripts/compare_gate.py ~/v2_runs/gate_int8_pre.json ~/v2_runs/gate_int8_post.json   # must print PASS
bash ~/reattention-v2/scripts/install_configs.sh 5
bash ~/reattention-v2/jobs/submit.sh p5_f3_niah64k_5depth 3
bash ~/reattention-v2/jobs/submit.sh p5_f3_int8_niah128k 3
bash ~/reattention-v2/jobs/submit.sh p5_f3_lb_old4 3
bash ~/reattention-v2/jobs/submit.sh p5_f3_lb_new4 3
# then the same four for f1; p5_m0_int8_niah128k only if the 128K reproduction check failed
```

Pair each run with its baseline using `score_with_ci.py --compare`, then run `phase5_verdict.py` per fix.
