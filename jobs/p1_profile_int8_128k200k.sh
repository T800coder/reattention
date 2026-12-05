#!/bin/bash
#SBATCH --partition=dgx
#SBATCH --qos=dgx
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --time=02:00:00
#SBATCH --job-name=v2_prof_int8_long
#SBATCH --output=/home/rethinkingai-self/24b0400/v2_prof_int8_long_%j.log
#SBATCH --error=/home/rethinkingai-self/24b0400/v2_prof_int8_long_%j.err
# Optional clean re-profile of INT8 at 128K and 200K with PYTORCH_CUDA_ALLOC_CONF set
# BEFORE profile_memory_speed.py initializes CUDA via torch.cuda.get_device_name(0).
source ~/reattention-v2/scripts/job_preamble.sh profile_int8_long 4096
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:24
set +e
OUT=~/v2_runs/${SLURM_JOB_ID}/profile
P=~/opencompass/outputs
F128=$(ls $P/niah_phase2_128k_int8/20260728_133747/predictions/*/Length128000Depth50_origin_en_128k.json)
F200=$(ls $P/niah_phase2_200k_int8/20260728_201659/predictions/*/Length200000Depth50_origin_en_128k.json)
run() { python ~/reattention-v2/scripts/profile_memory_speed.py --cache $1 --prompt-file $2 --repeats $3 --out $OUT/$1_$4.json; echo "exit $? for $1 $4"; }
run int8  $F128 1 128k
run int8  $F200 1 200k
