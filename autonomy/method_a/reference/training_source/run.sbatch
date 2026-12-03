#!/bin/bash
#SBATCH -J afn-A-5m
#SBATCH -A coursesf26ece365
#SBATCH -p scavenger-gpu
#SBATCH --gres=gpu:2080:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 6-00:00:00
#SBATCH --signal=B:TERM@180
#SBATCH -o /hpc/group/coursesf26ece365/afn_autonomous_forest_flight_navigation/projects/ue_airsim_drone_rl/runs/ld331/continuation_5m_20261112/slurm-%j.out
set -euo pipefail
ROOT=/hpc/group/coursesf26ece365/afn_autonomous_forest_flight_navigation
CODE=$ROOT/projects/ue_airsim_drone_rl/runs/ld331/continuation_5m_20261112
MODE=${1:-train}
source "$ROOT/shared/scripts/activate.sh"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=$CODE:$ROOT/projects/afn_benchmark
cd "$CODE"
mkdir -p "runs/$MODE"
exec 9>"runs/$MODE/run.lock"
flock -n 9 || { echo 'Run already active'; exit 1; }
python continuation.py verify
python -m unittest -v test_method_a test_continuation test_chase_camera > "runs/$MODE/cpu_tests_$SLURM_JOB_ID.txt" 2>&1
python driver.py "$MODE" &
DRIVER_PID=$!
trap 'kill -TERM "$DRIVER_PID" 2>/dev/null || true' TERM INT
set +e
wait "$DRIVER_PID"; rc=$?
if kill -0 "$DRIVER_PID" 2>/dev/null; then wait "$DRIVER_PID"; rc=$?; fi
exit "$rc"
