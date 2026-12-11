#!/usr/bin/env bash
# Plan-5 final training runs (training and validation data only): FF-rand, H-nom and H-rand, seeds 0-9, 3,000,000
# interactions each, with the settings in results_ext5/selected_hp.json (ext5/select.py). FF-nom is the frozen plan-3
# model-free policies (results_ext/final), not retrained. One job per seed; resumable (finished seeds skipped).
#   results_ext5/run_final.sh <arm: hnom | hrand | ffrand> [parallel jobs, default 2]
# One arm per call (each call stays under two hours on two cores).
set -euo pipefail
cd "$(dirname "$0")/.."
ARM=${1:?arm}; P=${2:-2}
J=results_ext5/jobs_final_$ARM.txt; : > $J
mkdir -p results_ext5/logs
for arm in $ARM; do
  read -r dl lg lr sd < <(python3 -c "import json; s=json.load(open('results_ext5/selected_hp.json'))['$arm']; print(s['delay'], s['lags'], s['lr'], s['std0'])")
  for s in 0 1 2 3 4 5 6 7 8 9; do
    [ -e results_ext5/final_$arm/${dl}_${lg}_$s.json ] && continue
    echo "python3 ext5/train.py --delay $dl --lags $lg --seeds $s-$s --steps 3000000 --lr $lr --std0 $sd --out results_ext5/final_$arm > results_ext5/logs/final_${arm}_$s.log 2>&1 && echo done $arm: \$(tail -1 results_ext5/logs/final_${arm}_$s.log)" >> $J
  done
done
export OMP_NUM_THREADS=1
xargs -P "$P" -I{} bash -c "{} || echo FAILED: {}" < $J
