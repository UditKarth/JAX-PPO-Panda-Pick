#!/usr/bin/env bash
# Phase 2 FALLBACK (only if Phase 1 overran): Brax PPO wall-clock to threshold vs num_envs.
#   bash scripts/03b_phase2_fallback_sweep.sh
# num_envs in {512, 2048, 8192}, same env-step budget. 2048 is the Phase 0 run (group "brax").
# Produces: results/figures/sweep_num_envs.{png,json}
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_venv
export JAX_DEFAULT_MATMUL_PRECISION=highest

for n in 512 8192; do
  R=runs/brax_dr-off_s0_envs$n
  supersede_if_stale $R
  [ -f $R/final.pkl ] || run_logged sweep_train_envs$n "$PY" train.py --algo brax --seed 0 --tag envs$n --set num_envs=$n
  collect
done
supersede_if_stale runs/brax_dr-off_s0
[ -f runs/brax_dr-off_s0/final.pkl ] || run_logged sweep_train_envs2048 "$PY" train.py --algo brax --seed 0
run_logged sweep_curves "$PY" curves.py runs/brax_dr-off_s0 runs/brax_dr-off_s0_envs512 runs/brax_dr-off_s0_envs8192 --n 256 --name sweep_num_envs
collect
echo "Next: bash scripts/99_publish.sh sweep"
