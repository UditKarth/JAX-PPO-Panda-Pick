#!/usr/bin/env bash
# Phase 2 / gate G2: nominal vs domain-randomised training, evaluated on the held-out
# friction x mass grid (64 paired episodes per cell).
#   bash scripts/03_phase2_dr.sh ours     # if G1 passed
#   bash scripts/03_phase2_dr.sh brax     # if G1 failed (the plan's cut-line)
# Resumable. Nominal seeds 0-1 are reused from Phase 1 when present.
# Produces: results/figures/phase2_curves_<trainer>.{png,json}, results/figures/g2_<trainer>.{png,json} (pre-registered pooled McNemar), GIFs.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_venv
export JAX_DEFAULT_MATMUL_PRECISION=highest
T=${1:?usage: 03_phase2_dr.sh ours|brax   (the trainer chosen at gate G1)}
[[ $T == ours || $T == brax ]] || { echo "trainer must be ours or brax" >&2; exit 1; }

for s in 0 1; do
  for dr in off on; do
    R=runs/${T}_dr-${dr}_s$s
    supersede_if_stale $R
    [ -f $R/final.pkl ] || run_logged phase2_train_${T}_dr-${dr}_s$s "$PY" train.py --algo $T --seed $s --dr $dr
  done
  collect
done

RUNS=$(ls -d runs/${T}_dr-{off,on}_s{0,1})
# Nominal-plan learning curves for all four runs (Phase 1 evals are cached).
# Also feeds G2's takeoff guard: a run that never learned the task is flagged.
run_logged phase2_curves "$PY" curves.py $RUNS --n 256 --name phase2_curves_$T
run_logged phase2_eval "$PY" evaluate.py $(for r in $RUNS; do echo $r/final.pkl; done) --plan grid --n 64
run_logged phase2_g2 "$PY" analyze.py g2 --algo $T $RUNS
run_logged phase2_normcheck "$PY" analyze.py normcheck runs/${T}_dr-on_s{0,1}
# Same held-out episode under both arms, at a low-friction / heavy cell outside the DR range.
for dr in off on; do
  run_logged phase2_render "$PY" render.py runs/${T}_dr-${dr}_s0/final.pkl --seed 100000 --friction 0.2 --mass 3.0 \
    --out "$RESULTS/videos/phase2_${T}_dr-${dr}_mu0.2_m3.gif" || echo "render failed (see log)"
done
collect
echo "Next: bash scripts/99_publish.sh phase2"
