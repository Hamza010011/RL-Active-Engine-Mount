#!/usr/bin/env bash
# Extension (direct harmonic control), DEVELOPMENT results only: training/validation profiles and the already-public
# severity bank; no confirmatory bank. Writes everything (summaries .md/.json, per-profile arrays .npz, figure) to
# results_ext/dev/. About 15 minutes on 2 cores.   Usage, from the repository root:  ./harmonic/dev/run_dev.sh [--refit]
#   --refit  re-fit the phase-memory parameters (CEM, seeded) and check they reproduce harmonic/dev/fit_memory.json
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT/harmonic/dev"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
PY=${PYTHON:-python3}
(cd "$ROOT" && $PY -m pytest -q tests/test_direct.py)
if [ "${1:-}" = "--refit" ]; then
  FIT_OUT="$ROOT/results_ext/dev/fit_memory_refit.json" $PY fit_memory.py
  $PY -c "import json,sys; a=json.load(open('fit_memory.json')); b=json.load(open(sys.argv[1])); assert a==b, (a,b); print('refit reproduces fit_memory.json')" "$ROOT/results_ext/dev/fit_memory_refit.json"
fi
$PY attribution.py        # switch attribution (archived FxLMS supervisors)
$PY command.py            # effect of the switch command on PPO
$PY val_summary.py        # validation cost, paper formula + paired bootstrap
$PY memory_ablation.py    # latched vs current phase, signed order-1 tracking traces
$PY update_rate.py        # 0.5 ms vs 20 ms update, with and without combustion variability
$PY update_rate_contrasts.py
$PY stability.py          # exact-model alpha range; extra actuator delay
echo "run_dev: outputs in $ROOT/results_ext/dev"
