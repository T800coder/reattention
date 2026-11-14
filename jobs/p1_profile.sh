#!/bin/bash
#SBATCH --partition=dgx
#SBATCH --qos=dgx
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --time=08:00:00
#SBATCH --job-name=v2_profile
#SBATCH --output=/home/rethinkingai-self/24b0400/v2_profile_%j.log
#SBATCH --error=/home/rethinkingai-self/24b0400/v2_profile_%j.err
# Phase 1: memory and speed. One fresh process per (cache, length). 16-bit is not run at
# 200K: it already ran out of memory at 128K (job 271513); 128K 16-bit is re-measured once.
source ~/reattention-v2/scripts/job_preamble.sh profile 4096
set +e
OUT=~/v2_runs/${SLURM_JOB_ID}/profile
P=~/opencompass/outputs
F32=$(ls $P/niah_phase2_32k/20260727_144505/predictions/*/Length32000Depth50_origin_en_128k.json)
F64=$(ls $P/niah_phase2_64k/20260727_144505/predictions/*/Length64000Depth50_origin_en_128k.json)
F128=$(ls $P/niah_phase2_128k_int8/20260728_133747/predictions/*/Length128000Depth50_origin_en_128k.json)
F200=$(ls $P/niah_phase2_200k_int8/20260728_201659/predictions/*/Length200000Depth50_origin_en_128k.json)
run() { python ~/reattention-v2/scripts/profile_memory_speed.py --cache $1 --prompt-file $2 --repeats $3 --out $OUT/$1_$4.json; echo "exit $? for $1 $4"; }
run 16bit $F32 3 32k
run int8  $F32 3 32k
run 16bit $F64 3 64k
run int8  $F64 3 64k
run int8  $F128 1 128k
run 16bit $F128 1 128k
run int8  $F200 1 200k
