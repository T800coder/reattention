#!/bin/bash
#SBATCH --partition=dgx
#SBATCH --qos=dgx
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --time=06:00:00
#SBATCH --job-name=v2_p0_repro
#SBATCH --output=/home/rethinkingai-self/24b0400/v2_p0_repro_%j.log
#SBATCH --error=/home/rethinkingai-self/24b0400/v2_p0_repro_%j.err
# Phase 0 gate. Reproduces July trials 0-9 at 64K depths 25/50 and adds trials 10-29.
source ~/reattention-v2/scripts/job_preamble.sh eval_v2_m0_niah64k_d25d50_n30.py 4096
python run.py eval/eval_v2_m0_niah64k_d25d50_n30.py --dump-eval-details
