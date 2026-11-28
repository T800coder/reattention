#!/bin/bash
#SBATCH --partition=dgx
#SBATCH --qos=dgx
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --time=01:00:00
#SBATCH --job-name=v2_p3_gate
#SBATCH --output=/home/rethinkingai-self/24b0400/v2_p3_gate_%j.log
#SBATCH --error=/home/rethinkingai-self/24b0400/v2_p3_gate_%j.err
# After apply_phase3_patches.sh: with F1 and F3 off, the 16-bit package must still produce
# July's saved prediction for trial 0 at 64K depth 50 (job 271582). Pass = reproduces_saved_prediction true.
source ~/reattention-v2/scripts/job_preamble.sh gate 4096
F64=$(ls ~/opencompass/outputs/niah_phase2_64k/20260727_144505/predictions/*/Length64000Depth50_origin_en_128k.json)
python ~/reattention-v2/scripts/profile_memory_speed.py --cache 16bit --prompt-file "$F64" --index 0 --repeats 1 \
    --out ~/v2_runs/${SLURM_JOB_ID}/gate_16bit_64k.json
grep -o '"reproduces_saved_prediction": [a-z]*' ~/v2_runs/${SLURM_JOB_ID}/gate_16bit_64k.json
