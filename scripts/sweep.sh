#!/bin/bash
# Shared sweep logic, sourced by run_language.sh / run_vision.sh / run_graph.sh.
#
# Expects: SCRIPT (python file), MODALITY, DATASETS, and optionally
#   MODES     (default "euclidean hyperbolic")
#   SEEDS     (default "0 1 2 3")
#   N_TRAINS  (default "full"; e.g. "1000 4000 16000 full" for a sample-size sweep;
#              the number of layers follows l_n = 1 + floor(log2(n/128)/2))
#   EXTRA     extra arguments passed to every run (e.g. "--full_graph" or "--epochs 5")
#   TASK_ID   run only the TASK_ID-th combination (0-based; used by Slurm arrays)
#   LIST=1    only print the combinations and their count
#   PYTHON    python executable (default: python of the activated venv)
#
# Every run is started with --resume: rerunning the same sweep / array task continues an
# interrupted run from its last.pt, and a finished run is not trained again. Logs are appended.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
VENV=${VENV:-/scratch/work/bosek1/gnn}
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f "$VENV/bin/activate" ]; then source "$VENV/bin/activate"; fi
PYTHON=${PYTHON:-python}
export PYTHONUNBUFFERED=1                               # live logs
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-4}}

MODES=${MODES:-"euclidean hyperbolic"}
SEEDS=${SEEDS:-"0 1 2 3"}
N_TRAINS=${N_TRAINS:-"full"}
EXTRA=${EXTRA:-""}
OUT_DIR=${OUT_DIR:-results}
LOG_DIR=${LOG_DIR:-logs/$MODALITY}
mkdir -p "$LOG_DIR"

COMBOS=()
for ds in $DATASETS; do for n in $N_TRAINS; do for mode in $MODES; do for seed in $SEEDS; do
  COMBOS+=("$ds $n $mode $seed")
done; done; done; done

if [ "${LIST:-0}" = "1" ]; then
  for i in "${!COMBOS[@]}"; do echo "$i: ${COMBOS[$i]}"; done
  echo "total: ${#COMBOS[@]} runs  (Slurm: --array=0-$(( ${#COMBOS[@]} - 1 )))"
  exit 0
fi

if [ -n "${TASK_ID:-}" ]; then
  if [ "$TASK_ID" -ge "${#COMBOS[@]}" ]; then echo "TASK_ID $TASK_ID >= ${#COMBOS[@]} combinations"; exit 1; fi
  SELECTED=("${COMBOS[$TASK_ID]}")
else
  SELECTED=("${COMBOS[@]}")
fi

FAILED=0
for combo in "${SELECTED[@]}"; do
  read -r ds n mode seed <<< "$combo"
  NARG=""; [ "$n" != "full" ] && NARG="--n_train $n"
  LOG="$LOG_DIR/${ds}_${mode}_n${n}_seed${seed}${EXTRA:+_$(echo "$EXTRA" | tr -c 'A-Za-z0-9_.-' '_' | sed 's/_*$//')}.log"
  echo ">>> $(date '+%F %T') $SCRIPT --dataset $ds --mode $mode --seed $seed $NARG $EXTRA  (log: $LOG)"
  echo "=== $(date "+%F %T") ===" >> "$LOG"
  $PYTHON "$SCRIPT" --dataset "$ds" --mode "$mode" --seed "$seed" $NARG --out_dir "$OUT_DIR" --resume $EXTRA >> "$LOG" 2>&1
  status=$?
  if [ $status -eq 0 ]; then grep "^FINAL" "$LOG" | tail -1
  else echo "!!! run failed (exit $status), see $LOG"; tail -5 "$LOG"; FAILED=$((FAILED + 1)); fi
done
echo "done: ${#SELECTED[@]} run(s), $FAILED failed"
exit $FAILED
