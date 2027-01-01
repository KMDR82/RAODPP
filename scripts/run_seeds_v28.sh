#!/usr/bin/env bash
# run_seeds_v28.sh: extend every VisDrone condition to five seeds (protocol v2.8).
#
# Adds seeds 7 and 11 to the ten conditions that have three, bringing each to five.
# The baseline E0 already has ten; its five-seed subset is 42, 123, 2024, 7, 11, the
# same set as every other condition, so the comparison stays paired.
#
# It also retrains R1536 seed 42. That run was trained at a per-image batch of 6 while its
# two siblings used 4, after an OOM lowered the setting mid-grid. The nominal batch of 64
# is preserved by accumulation, but BatchNorm statistics are not, and protocol v2.6
# rejected a P2 point at 1280 for exactly that reason. The batch-6 run is kept at
# model/runs_batch6_r1536/, outside the run table.
#
# Every other setting is read from the existing runs by train_resolution.py and is
# unchanged: 200 epochs, patience 30, workers 8, deterministic true, pretrained weights,
# nbs 64, and the per-condition batch frozen in that script's GRID.
#
# One condition and seed per process, because allocator fragmentation across consecutive
# runs in one process is what caused the OOM failures seen earlier in the study.
#
#   bash scripts/run_seeds_v28.sh            # run them
#   bash scripts/run_seeds_v28.sh --dry-run  # print the plan and the estimate
#
# Safe to interrupt and restart: train_resolution.py skips a run that already has weights,
# an epoch log and a row in runs.csv.
set -u

ROOT="${RAODPP_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PY="$ROOT/.venv/bin/python"
TRAIN="$ROOT/scripts/train_resolution.py"
LOGDIR="$ROOT/output/logs"
PROGRESS="$LOGDIR/seeds_v28_progress.tsv"
DRY=0
[ "${1:-}" = "--dry-run" ] && DRY=1

[ -x "$PY" ] || { echo "no interpreter at $PY"; exit 1; }
[ -f "$TRAIN" ] || { echo "no training script at $TRAIN"; exit 1; }
mkdir -p "$LOGDIR"

# condition  seed  estimated hours (from train_hours in runs.csv)
# Ordered so that the cheapest condition runs first as a pipeline check, then the arms
# that carry the pre-registered comparison, then the exploratory mixed path.
PLAN=(
  "S640 7 1.97"    "S640 11 1.97"
  "R1536 42 9.27"  "R1536 7 9.27"   "R1536 11 9.27"
  "M640 7 2.90"    "M640 11 2.90"
  "L640 7 3.94"    "L640 11 3.94"
  "R960 7 3.24"    "R960 11 3.24"
  "R1280 7 5.73"   "R1280 11 5.73"
  "P640 7 4.94"    "P640 11 4.94"
  "P960 7 10.87"   "P960 11 10.87"
  "S960 7 3.19"    "S960 11 3.19"
  "S1280 7 6.50"   "S1280 11 6.50"
)

total=0
for e in "${PLAN[@]}"; do
  set -- $e
  total=$(echo "$total + $3" | bc -l)
done

echo "=== protocol v2.8: five seeds per VisDrone condition ==="
echo "root      : $ROOT"
echo "runs      : ${#PLAN[@]}"
printf "estimate  : %.1f hours\n" "$total"
echo "data      : $(grep '^path:' "$ROOT/dataset/visdrone_raodpp.yaml" | awk '{print $2}')"
echo

if [ "$DRY" -eq 1 ]; then
  i=0
  for e in "${PLAN[@]}"; do
    set -- $e
    i=$((i+1))
    printf "  %2d/%d  %-6s seed %-3s ~%5.2f h\n" "$i" "${#PLAN[@]}" "$1" "$2" "$3"
  done
  echo
  echo "(dry run, nothing was trained)"
  exit 0
fi

# refuse to start beside another training process, as the cost protocol requires
if pgrep -f "train_resolution.py|train_e0.py|train_treatments.py" | grep -qv "^$$\$"; then
  echo "another training process is already running; stop it first."
  exit 1
fi

[ -f "$PROGRESS" ] || printf "run_id\tstarted\tfinished\tminutes\tstatus\n" > "$PROGRESS"

i=0
started_all=$(date +%s)
for e in "${PLAN[@]}"; do
  set -- $e
  cond="$1"; seed="$2"; est="$3"
  i=$((i+1))
  rid="${cond}_visdrone_s${seed}"
  log="$LOGDIR/${rid}.log"

  echo "----------------------------------------------------------------"
  printf "[%2d/%d] %s  (estimated %.2f h)  %s\n" "$i" "${#PLAN[@]}" "$rid" "$est" "$(date '+%F %T')"

  t0=$(date +%s)
  "$PY" "$TRAIN" --conditions "$cond" --seeds "$seed" \
        --dataset visdrone --workers 8 --deterministic true \
        >> "$log" 2>&1
  rc=$?
  t1=$(date +%s)
  mins=$(( (t1 - t0) / 60 ))

  if [ $rc -eq 0 ]; then
    status=ok
  else
    status="failed(rc=$rc)"
    echo "  FAILED after ${mins} min; see $log"
    tail -5 "$log" | sed 's/^/    /'
  fi
  printf "%s\t%s\t%s\t%s\t%s\n" "$rid" "$(date -d @$t0 '+%F %T')" \
         "$(date -d @$t1 '+%F %T')" "$mins" "$status" >> "$PROGRESS"
  printf "  %s after %d min\n" "$status" "$mins"

  elapsed=$(( (t1 - started_all) / 60 ))
  printf "  elapsed %d h %d min over %d of %d runs\n" \
         $((elapsed / 60)) $((elapsed % 60)) "$i" "${#PLAN[@]}"
done

echo
echo "=== finished ==="
column -t "$PROGRESS"
echo
echo "Next: scripts/finalize_runs.py for any run whose row is missing, then"
echo "scripts/measure_cost_only.py on an idle GPU for the new runs' cost."
