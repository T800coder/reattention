#!/bin/bash
#SBATCH --partition=dgx
#SBATCH --qos=dgx
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --time=01:00:00
#SBATCH --job-name=v2_p5_gate_int8
#SBATCH --output=/home/rethinkingai-self/24b0400/v2_p5_gate_int8_%j.log
#SBATCH --error=/home/rethinkingai-self/24b0400/v2_p5_gate_int8_%j.err
# Phase 5 gate for the INT8 package. Submit twice:
#   sbatch ~/reattention-v2/jobs/p5_gate_int8.sh pre    # BEFORE apply_phase5_int8_patches.sh
#   sbatch ~/reattention-v2/jobs/p5_gate_int8.sh post   # AFTER it
# Pass = scripts/compare_gate.py finds the two output texts identical (F1 and F3 switched off
# must not change anything). Prompt: July INT8 64K job 271837, depth 50, trial 0.
LABEL=${1:?pre or post}
source ~/reattention-v2/scripts/job_preamble.sh gate_int8_$LABEL 4096
F64=$(ls ~/opencompass/outputs/niah_phase2_64k_int8/20260727_224137/predictions/*/Length64000Depth50_origin_en_128k.json)
python ~/reattention-v2/scripts/profile_memory_speed.py --cache int8 --prompt-file "$F64" --index 0 --repeats 1 \
    --new-tokens 32 --out ~/v2_runs/gate_int8_${LABEL}.json
cp ~/v2_runs/gate_int8_${LABEL}.json ~/v2_runs/${SLURM_JOB_ID}/
