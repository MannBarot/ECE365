#!/bin/bash
set -euo pipefail
ROOT=/hpc/group/coursesf26ece365/afn_autonomous_forest_flight_navigation
CODE=$ROOT/projects/ue_airsim_drone_rl/runs/ld331/continuation_5m_20261112
MODE=${1:?mode}
source "$ROOT/shared/scripts/activate.sh"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=$CODE:$ROOT/projects/afn_benchmark
export AIRSIM_SETTINGS=$ROOT/projects/afn_benchmark/dcc/settings.json
export WATCH_ROOT_PID=$$
cd "$CODE"
LABEL=train
if [[ "$MODE" == smoke* ]]; then LABEL=smoke; fi
if [[ "$MODE" == probe ]]; then LABEL=probe; fi
OUT=$CODE/runs/$LABEL
ATTEMPT=${SLURM_JOB_ID:-local}_$(date +%s)_$$
mkdir -p "$OUT/monitor"
PY_PID=''; WATCH_PID=''; UE_PID=''
cleanup_worker() {
    trap - EXIT TERM INT
    [ -z "$PY_PID" ] || kill -TERM "$PY_PID" 2>/dev/null || true
    [ -z "$WATCH_PID" ] || kill "$WATCH_PID" 2>/dev/null || true
    if [ -n "$UE_PID" ]; then
        kill -- -"$UE_PID" 2>/dev/null || true
        sleep 2
        kill -KILL -- -"$UE_PID" 2>/dev/null || true
        wait "$UE_PID" 2>/dev/null || true
    fi
    type _afn_unlock >/dev/null 2>&1 && _afn_unlock || true
}
trap cleanup_worker EXIT
source "$ROOT/shared/scripts/start_blocks.sh" "$OUT/sim_$ATTEMPT"
trap cleanup_worker EXIT
trap 'cleanup_worker; exit 143' TERM INT
if [ "$MODE" = probe ]; then python native_probe.py & else python continuation.py "$MODE" & fi
PY_PID=$!
python guard.py --root $$ --target "$PY_PID" --out "$OUT/monitor/memory_$ATTEMPT.jsonl" &
WATCH_PID=$!
set +e
wait "$PY_PID"; rc=$?
PY_PID=''
exit "$rc"
