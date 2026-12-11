#!/bin/bash
# one tuning run: arm lr std0 seed -> results_ext/tune/<arm>_lr<lr>_s<std0>/
set -e
cd "$(dirname "$0")/../.."
d=results_ext/tune/${1}_lr${2}_s${3}
mkdir -p $d
OMP_NUM_THREADS=1 python3 harmonic/train_arms.py $1 --seeds $4-$4 --steps 1000000 --eval-every 50000 --lr $2 --std0 $3 --out $d > $d/log.txt 2>&1 || echo "FAILED $1 $2 $3" >> $d/log.txt
echo "done $1 lr=$2 std0=$3: $(grep 'best val J' $d/log.txt)"
