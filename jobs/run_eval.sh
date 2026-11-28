#!/bin/bash
#SBATCH --partition=dgx
#SBATCH --qos=dgx
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --output=/home/rethinkingai-self/24b0400/v2_%x_%j.log
#SBATCH --error=/home/rethinkingai-self/24b0400/v2_%x_%j.err
# One generic job for every run in reattn_v2/runs.py. Submit with jobs/submit.sh, not directly.
RUN=${1:?run name}
WIN=${2:?native window}
source ~/reattention-v2/scripts/job_preamble.sh "eval_v2_${RUN}.py" "$WIN"
python run.py "eval/eval_v2_${RUN}.py" --dump-eval-details
echo "exit $? at $(date -Is)" >> ~/v2_runs/${SLURM_JOB_ID}/manifest.txt
