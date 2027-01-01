#!/usr/bin/env bash
# run_resolution.sh: protocol v2.0 phases A+B, crash-resilient.
#   nohup bash scripts/run_resolution.sh > /dev/null 2>&1 &
#   tail -f output/logs/res_latest.log
set -u
ROOT="${RAODPP_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"; LOGDIR="$ROOT/output/logs"; mkdir -p "$LOGDIR"
LOG="$LOGDIR/res_$(date +%Y%m%d_%H%M%S).log"; ln -sf "$LOG" "$LOGDIR/res_latest.log"
attempt=1
echo "=== run_resolution.sh started $(date) ===" | tee -a "$LOG"
while [ "$attempt" -le 50 ]; do
  [ -f "$ROOT/output/STOP_RES" ] && { echo "STOP file present" | tee -a "$LOG"; break; }
  echo "--- attempt $attempt $(date) ---" | tee -a "$LOG"
  source "$ROOT/.venv/bin/activate"
  python -u "$ROOT/scripts/train_resolution.py" 2>&1 | tee -a "$LOG"
  [ "${PIPESTATUS[0]}" -eq 0 ] && { echo "=== clean exit $(date) ===" | tee -a "$LOG"; break; }
  sleep 60; attempt=$((attempt+1))
done
