#!/usr/bin/env bash
# Final runs for plan 4: ten seeds (0-9) per algorithm at 504,000 interactions with the settings in
# results_sac/selected_hp.json; best and final checkpoints and wall times kept. Resumable (finished seeds skipped).
# Two jobs at a time, one core each (timings are per run on one core, without contention).
#   results_sac/run_final.sh ppo|sac|td3
set -euo pipefail
cd "$(dirname "$0")/.."
A=${1:?usage: run_final.sh ppo|sac|td3}
hp() { python3 -c "import json; print(json.load(open('results_sac/selected_hp.json'))['$A']['$1'])"; }
J=results_sac/jobs_final_$A.txt; : > $J
for s in 0 1 2 3 4 5 6 7 8 9; do
  [ -e results_sac/final_$A/modelfree_$s.json ] && continue
  case $A in
    ppo) cmd="python3 harmonic/train_matched.py modelfree --seeds $s-$s --steps 504000 --lr $(hp lr) --std0 $(hp std0) --out results_sac/final_ppo";;
    sac) cmd="python3 harmonic/train_sac.py modelfree --seeds $s-$s --steps 504000 --lr $(hp lr) --h $(hp h) --updates $(hp updates) --out results_sac/final_sac";;
    td3) cmd="python3 harmonic/train_td3.py modelfree --seeds $s-$s --steps 504000 --lr $(hp lr) --expl $(hp expl) --updates $(hp updates) --out results_sac/final_td3";;
  esac
  echo "$cmd > results_sac/logs/final_${A}_$s.log 2>&1 && echo done $A seed $s: \$(tail -1 results_sac/logs/final_${A}_$s.log)" >> $J
done
export OMP_NUM_THREADS=1
xargs -P 2 -I{} bash -c "{} || echo FAILED: {}" < $J
