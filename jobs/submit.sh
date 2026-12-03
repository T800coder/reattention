#!/bin/bash
# Submit one v2 run. Default cap is 1 job at a time; pass MAX_JOBS (up to 3) where authorized.
#   bash ~/reattention-v2/jobs/submit.sh p1_b0_trunc3500_old4
#   bash ~/reattention-v2/jobs/submit.sh p2_m0_new4 3
set -euo pipefail
RUN=${1:?run name, see reattn_v2/runs.py}
MAX_JOBS=${2:-1}
case "$MAX_JOBS" in
  1|2|3) ;;
  *) echo "REFUSED: MAX_JOBS must be 1, 2, or 3 (got '$MAX_JOBS')"; exit 1 ;;
esac
ACTIVE=$(squeue -u "$USER" -h | wc -l | tr -d ' ')
if [ "$ACTIVE" -ge "$MAX_JOBS" ]; then
  echo "REFUSED: $ACTIVE job(s) already queued or running (max $MAX_JOBS)"
  squeue -u "$USER"
  exit 1
fi
if squeue -u "$USER" -h -o "%j" | grep -qx "v2_${RUN}"; then
  echo "REFUSED: v2_${RUN} is already queued or running"
  squeue -u "$USER"
  exit 1
fi
read -r HOURS WIN < <(python3 -c "
import sys; sys.path.insert(0, '$HOME/reattention-v2')
from reattn_v2.runs import BY_NAME, TIME_LIMIT_H
r = BY_NAME['$RUN']; print(TIME_LIMIT_H[r.name], r.native_window)")
[ -f ~/opencompass/eval/eval_v2_${RUN}.py ] || { echo "REFUSED: config not installed; run install_configs.sh"; exit 1; }
cd ~
sbatch --job-name="v2_${RUN}" --time="${HOURS}:00:00" ~/reattention-v2/jobs/run_eval.sh "$RUN" "$WIN"
