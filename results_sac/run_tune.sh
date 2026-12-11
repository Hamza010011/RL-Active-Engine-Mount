#!/usr/bin/env bash
# Resumable (completed runs are skipped). Tuning at 504,000 interactions (validation only, one seed per setting). Batch "short": PPO (12) and SAC with 4
# updates per vector step (6); batch "long": SAC with 16 updates per vector step (6). Two jobs at a time, one core each.
set -euo pipefail
cd "$(dirname "$0")/.."
B=${1:?usage: run_tune.sh short|long}
J=results_sac/jobs_$B.txt; : > $J
if [ "$B" = short ]; then
  i=0
  for lr in 3e-4 1e-3; do for sd in 0.3 0.1 0.05 0.03 0.02 0.01; do i=$((i+1)); s=$((200+i))
    [ -e results_sac/tune_ppo/modelfree_$s.json ] || echo "python3 harmonic/train_arms.py modelfree --seeds $s-$s --steps 504000 --eval-every 100000 --lr $lr --std0 $sd --out results_sac/tune_ppo > results_sac/logs/ppo_$s.log 2>&1 && echo done ppo lr=$lr std0=$sd: \$(tail -1 results_sac/logs/ppo_$s.log)" >> $J; done; done
fi
i=0
for G in 4 16; do for lr in 3e-4 1e-3; do for h in -1 -2 -3; do i=$((i+1)); s=$((300+i))
  if { [ "$B" = short ] && [ $G = 4 ]; } || { [ "$B" = long ] && [ $G = 16 ]; }; then
    [ -e results_sac/tune_sac/modelfree_$s.json ] || echo "python3 harmonic/train_sac.py modelfree --seeds $s-$s --steps 504000 --lr $lr --h $h --updates $G --out results_sac/tune_sac > results_sac/logs/sac_$s.log 2>&1 && echo done sac G=$G lr=$lr h=$h: \$(tail -1 results_sac/logs/sac_$s.log)" >> $J
  fi; done; done; done
export OMP_NUM_THREADS=1
xargs -P 2 -I{} bash -c "{} || echo FAILED: {}" < $J
