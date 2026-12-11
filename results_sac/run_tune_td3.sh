#!/usr/bin/env bash
# TD3 tuning at 504,000 interactions (validation only, one seed per setting): lr x exploration noise x updates per
# vector step. Batch "short": 4 updates (6 settings); batch "long": 16 updates (6). Two jobs at a time, one core each.
set -euo pipefail
cd "$(dirname "$0")/.."
B=${1:?usage: run_tune_td3.sh short|long}
J=results_sac/jobs_td3_$B.txt; : > $J
i=0
for G in 4 16; do for lr in 3e-4 1e-3; do for ex in 0.1 0.03 0.01; do i=$((i+1)); s=$((400+i))
  if { [ "$B" = short ] && [ $G = 4 ]; } || { [ "$B" = long ] && [ $G = 16 ]; }; then
    [ -e results_sac/tune_td3/modelfree_$s.json ] || echo "python3 harmonic/train_td3.py modelfree --seeds $s-$s --steps 504000 --lr $lr --expl $ex --updates $G --out results_sac/tune_td3 > results_sac/logs/td3_$s.log 2>&1 && echo done td3 G=$G lr=$lr expl=$ex: \$(tail -1 results_sac/logs/td3_$s.log)" >> $J
  fi; done; done; done
export OMP_NUM_THREADS=1
xargs -P 2 -I{} bash -c "{} || echo FAILED: {}" < $J
