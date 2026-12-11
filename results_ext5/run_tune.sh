#!/usr/bin/env bash
# Plan-5 tuning (validation only), 1,000,000 interactions per setting, one seed per setting, as plan 3.
#   FF-rand: lr 3e-4/1e-3 x std0 0.01/0.02/0.03/0.05/0.1/0.3 (plan 3's grid), seeds 501-512
#   H-nom  : lags dense12/dense25/spaced x lr 3e-4/1e-3 x std0 0.02/0.03, seeds 521-532
#   H-rand : same grid, seeds 541-552
# Resumable (finished settings skipped). Two jobs at a time, one core each.
set -euo pipefail
cd "$(dirname "$0")/.."
J=results_ext5/jobs_tune.txt; : > $J
add() {  # name seed delay lags lr std0
  [ -e results_ext5/tune/$1/$3_$4_$2.json ] && return 0
  echo "python3 ext5/train.py --delay $3 --lags $4 --seeds $2-$2 --steps 1000000 --lr $5 --std0 $6 --out results_ext5/tune/$1 > results_ext5/logs/tune_$1_$2.log 2>&1 && echo done $1 $4 lr=$5 std0=$6: \$(tail -1 results_ext5/logs/tune_$1_$2.log)" >> $J
}
s=500; for lr in 3e-4 1e-3; do for sd in 0.01 0.02 0.03 0.05 0.1 0.3; do s=$((s+1)); add ffrand $s rand none $lr $sd; done; done
for arm in hnom hrand; do
  [ $arm = hnom ] && { s=520; dl=nominal; } || { s=540; dl=rand; }
  for lg in dense12 dense25 spaced; do for lr in 3e-4 1e-3; do for sd in 0.02 0.03; do s=$((s+1)); add $arm $s $dl $lg $lr $sd; done; done; done
done
export OMP_NUM_THREADS=1
xargs -P 2 -I{} bash -c "{} || echo FAILED: {}" < $J
