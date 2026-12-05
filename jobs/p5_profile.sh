#!/bin/bash
#SBATCH --partition=dgx
#SBATCH --qos=dgx
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --time=06:00:00
#SBATCH --job-name=v2_p5_profile
#SBATCH --output=/home/rethinkingai-self/24b0400/v2_p5_profile_%j.log
#SBATCH --error=/home/rethinkingai-self/24b0400/v2_p5_profile_%j.err
# Phase 5 profile, with the fixed profiler (allocator setting applied before CUDA starts,
# decode speed from per-step timestamps).
#  A. INT8 at 128K and 200K: peak memory, and the 128K reproduction check against July 272261's
#     saved prediction (decides whether Phase 5's 128K runs pair with 272261 or need p5_m0_int8_niah128k).
#  B. 16-bit and INT8 at 32K and 64K, 3 repeats, 64 new tokens: decode speed.
# Run only when no other job is running (timing must not share a node with another job of yours).
source ~/reattention-v2/scripts/job_preamble.sh p5_profile 4096
set +e
OUT=~/v2_runs/${SLURM_JOB_ID}/profile
P=~/opencompass/outputs
F32=$(ls $P/niah_phase2_32k/20260727_144505/predictions/*/Length32000Depth50_origin_en_128k.json)
F64=$(ls $P/niah_phase2_64k/20260727_144505/predictions/*/Length64000Depth50_origin_en_128k.json)
F128=$(ls $P/niah_phase2_128k_int8/20260728_133747/predictions/*/Length128000Depth50_origin_en_128k.json)
F200=$(ls $P/niah_phase2_200k_int8/20260728_201659/predictions/*/Length200000Depth50_origin_en_128k.json)
run() { python ~/reattention-v2/scripts/profile_memory_speed.py --cache $1 --prompt-file $2 --repeats $3 --new-tokens $4 --out $OUT/$1_$5.json; echo "exit $? for $1 $5"; }
run int8  $F128 1 32 128k
run int8  $F200 1 32 200k
run 16bit $F32  3 64 32k
run int8  $F32  3 64 32k
run 16bit $F64  3 64 64k
run int8  $F64  3 64 64k
