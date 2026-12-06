#!/usr/bin/env bash
# Usage: scripts/run_phase.sh {0|1|2}
#   0: Brax reference, seed 0 (gate G0: throughput + a lift on video)
#   1: ours vs brax, seeds 0-2, nominal (gate G1)
#   2: nominal vs DR, seeds 0-1, with the trainer chosen at G1 (TRAINER=ours|brax)
set -euo pipefail
unset LD_LIBRARY_PATH
export JAX_DEFAULT_MATMUL_PRECISION=highest  # TF32 off for the comparison runs
PY=.venv/bin/python
case "${1:?phase}" in
  0)
    $PY train.py --algo brax --seed 0
    $PY evaluate.py runs/brax_dr-off_s0/final.pkl --plan nominal --n 1024
    ;;
  1)
    for s in 0 1 2; do
      for algo in ours brax; do
        [ -f runs/${algo}_dr-off_s$s/final.pkl ] || $PY train.py --algo $algo --seed $s
      done
    done
    $PY evaluate.py runs/*_dr-off_s[012]/final.pkl --plan nominal --n 1024
    $PY curves.py runs/*_dr-off_s[012]
    $PY analyze.py g1 runs/*_dr-off_s[012]
    ;;
  2)
    T=${TRAINER:?set TRAINER=ours or brax per gate G1}
    for s in 0 1; do
      for dr in off on; do
        [ -f runs/${T}_dr-${dr}_s$s/final.pkl ] || $PY train.py --algo $T --seed $s --dr $dr
      done
    done
    $PY evaluate.py runs/${T}_dr-*_s[01]/final.pkl --plan grid --n 64
    $PY analyze.py g2 --algo $T runs/${T}_dr-*_s[01]
    ;;
esac
