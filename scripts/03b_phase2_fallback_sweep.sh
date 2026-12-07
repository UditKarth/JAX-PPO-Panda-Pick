#!/usr/bin/env bash
# Phase 2 fallback, run because DR did not produce a valid comparison (see Journal):
# our PPO's wall-clock and throughput vs num_envs, same env-step budget and same
# SGD updates (num_envs x unrolls per train step is held at 16,384).
#   bash scripts/03b_phase2_fallback_sweep.sh
# num_envs in {512, 2048, 8192}. 2048 reuses the three Phase 1 runs (group "ours").
# 512 and 8192 get seeds 0-1: takeoff time varies by seed (epoch 13-22 at 2048),
# so time to threshold from one seed would mostly measure takeoff luck.
# Produces: results/figures/sweep_num_envs.{png,json}, sweep_table.{png,json}
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_venv
export JAX_DEFAULT_MATMUL_PRECISION=highest

for s in 0 1 2; do
  [ -f runs/ours_dr-off_s$s/final.pkl ] || { echo "missing runs/ours_dr-off_s$s: run 02_phase1 first" >&2; exit 1; }
done
for n in 512 8192; do
  for s in 0 1; do
    R=runs/ours_dr-off_s${s}_envs$n
    supersede_if_stale $R
    # A failure here (e.g. OOM at 8192) is logged and the sweep goes on without it.
    [ -f $R/final.pkl ] || run_logged sweep_train_envs${n}_s$s "$PY" train.py --algo ours --seed $s --tag envs$n --set num_envs=$n \
      || echo "envs$n seed $s failed (see results/logs/sweep_train_envs${n}_s$s.log)"
    collect
  done
done
RUNS=$(ls -d runs/ours_dr-off_s{0,1,2} runs/ours_dr-off_s{0,1}_envs{512,8192} 2>/dev/null | while read r; do [ -f $r/final.pkl ] && echo $r; done)
run_logged sweep_curves "$PY" curves.py $RUNS --n 256 --name sweep_num_envs
run_logged sweep_table "$PY" analyze.py sweep results/figures/sweep_num_envs.json
collect
echo "Next: bash scripts/99_publish.sh sweep"
