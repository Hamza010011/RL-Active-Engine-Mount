#!/bin/bash
# Exploratory pilot of the three direct-RL arms: 10 seeds (0-9) per arm with the hyper-parameters selected in
# results_ext/tune/selected_hp.json, STEPS simulator steps each, two runs in parallel (one per core).
# Usage: results_ext/pilot/run_pilot.sh [STEPS] [FIRST_SEED] [LAST_SEED]   (defaults 3,000,000, 0, 9)
set -e
cd "$(dirname "$0")/../.."
STEPS=${1:-3000000}; S0=${2:-0}; S1=${3:-9}
OUT=results_ext/pilot
mkdir -p $OUT/logs
python3 - "$STEPS" "$S0" "$S1" > $OUT/jobs_${S0}-${S1}.txt <<'PY'
import json, sys
hp = json.load(open("results_ext/tune/selected_hp.json"))
for seed in range(int(sys.argv[2]), int(sys.argv[3]) + 1):
    for arm in ("residual", "scratch", "modelfree"):
        print(arm, hp[arm]["lr"], hp[arm]["std0"], seed, sys.argv[1])
PY
one() {
  arm=$1; lr=$2; s0=$3; seed=$4; steps=$5
  OMP_NUM_THREADS=1 python3 harmonic/train_arms.py $arm --seeds $seed-$seed --steps $steps --eval-every 100000 \
      --lr $lr --std0 $s0 --out results_ext/pilot > results_ext/pilot/logs/${arm}_${seed}.log 2>&1 \
    && echo "done $arm seed $seed: $(grep 'best val J' results_ext/pilot/logs/${arm}_${seed}.log)" \
    || echo "FAILED $arm seed $seed"
}
export -f one
xargs -P 2 -L 1 bash -c 'one "$@"' _ < $OUT/jobs_${S0}-${S1}.txt
