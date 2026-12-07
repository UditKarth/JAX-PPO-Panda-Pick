#!/usr/bin/env bash
# Phase 1 / gate G1: our PPO vs Brax PPO, 3 seeds each, nominal physics, same budget.
#   bash scripts/02_phase1_ours_vs_brax.sh
# Resumable: finished runs (final.pkl present) are skipped. Brax seed 0 comes from Phase 0.
# Produces: results/figures/phase1_curves.{png,json}, results/figures/g1.json, a GIF of our policy.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_venv
export JAX_DEFAULT_MATMUL_PRECISION=highest

for s in 0 1 2; do
  for algo in ours brax; do
    R=runs/${algo}_dr-off_s$s
    supersede_if_stale $R
    [ -f $R/final.pkl ] || run_logged phase1_train_${algo}_s$s "$PY" train.py --algo $algo --seed $s
  done
  collect  # after each seed, so a crash later still leaves results to publish
done

RUNS=$(ls -d runs/{ours,brax}_dr-off_s{0,1,2})
run_logged phase1_eval "$PY" evaluate.py $(for r in $RUNS; do echo $r/final.pkl; done) --plan nominal --n 1024
run_logged phase1_curves "$PY" curves.py $RUNS --n 256 --name phase1_curves
run_logged phase1_g1 "$PY" analyze.py g1 $RUNS
run_logged phase1_normcheck "$PY" analyze.py normcheck $RUNS
run_logged phase1_render "$PY" render.py runs/ours_dr-off_s0/final.pkl --seed 100000 --out "$RESULTS/videos/phase1_ours_s0_ep100000.gif" \
  || echo "render failed (see log)"
collect
echo "G1 verdict is in results/figures/g1.json. Next: bash scripts/99_publish.sh phase1"
