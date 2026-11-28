#!/bin/bash
# Submit one v2 run. Refuses if any of your jobs is already queued or running (one at a time).
#   bash ~/reattention-v2/jobs/submit.sh p1_b0_trunc3500_old4
set -euo pipefail
RUN=${1:?run name, see reattn_v2/runs.py}
if [ -n "$(squeue -u "$USER" -h)" ]; then echo "REFUSED: a job is already queued or running"; squeue -u "$USER"; exit 1; fi
read -r HOURS WIN < <(python3 -c "
import sys; sys.path.insert(0, '$HOME/reattention-v2')
from reattn_v2.runs import BY_NAME, TIME_LIMIT_H
r = BY_NAME['$RUN']; print(TIME_LIMIT_H[r.name], r.native_window)")
[ -f ~/opencompass/eval/eval_v2_${RUN}.py ] || { echo "REFUSED: config not installed; run install_configs.sh"; exit 1; }
cd ~
sbatch --job-name="v2_${RUN}" --time="${HOURS}:00:00" ~/reattention-v2/jobs/run_eval.sh "$RUN" "$WIN"
