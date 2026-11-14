#!/bin/bash
#SBATCH --partition=dgx
#SBATCH --qos=dgx
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --time=06:00:00
#SBATCH --job-name=v2_b0
#SBATCH --output=/home/rethinkingai-self/24b0400/v2_b0_%j.log
#SBATCH --error=/home/rethinkingai-self/24b0400/v2_b0_%j.err
# Phase 1: B0, full attention truncated to 3,500 tokens (both ends), 4 July tasks, 200 samples each.
source ~/reattention-v2/scripts/job_preamble.sh eval_v2_b0_trunc3500_4tasks.py 4096
python run.py eval/eval_v2_b0_trunc3500_4tasks.py --dump-eval-details
