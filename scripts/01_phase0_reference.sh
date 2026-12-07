#!/usr/bin/env bash
# Phase 0 / gate G0: Brax PPO reference, seed 0, nominal physics.
#   bash scripts/01_phase0_reference.sh
# Produces: throughput + wall-clock (results/runs/brax_dr-off_s0/config.json, metrics.jsonl),
# success on 1024 held-out episodes, normaliser check, 3 rollout GIFs to watch for a lift.
# This run is reused as Brax seed 0 in Phase 1.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_venv
export JAX_DEFAULT_MATMUL_PRECISION=highest  # TF32 off: same setting as every comparison run

R=runs/brax_dr-off_s0
supersede_if_stale $R
[ -f $R/final.pkl ] || run_logged phase0_train "$PY" train.py --algo brax --seed 0
run_logged phase0_eval "$PY" evaluate.py $R/final.pkl --plan nominal --n 1024
run_logged phase0_normcheck "$PY" analyze.py normcheck $R
for s in 100000 100001 100002; do
  run_logged phase0_render "$PY" render.py $R/final.pkl --seed $s --out "$RESULTS/videos/phase0_brax_s0_ep$s.gif" \
    || echo "render failed (see results/logs/phase0_render.log); install libosmesa6 or try MUJOCO_GL=egl"
done
collect

"$PY" - <<'EOF' | tee "$RESULTS/phase0_summary.txt"
import json
c = json.load(open("runs/brax_dr-off_s0/config.json"))
s = json.load(open("runs/brax_dr-off_s0/eval_nominal/final/summary.json"))
t = c["timing"]
print("device:", c["device"], "| matmul precision:", c["matmul_precision"], "| clock:", c.get("clock"))
print("env steps:", c["schedule"]["total_env_steps"], "| total wall-clock (s):", round(t["wall_seconds"], 1))
print("steady env-steps/s (median epoch >= 3, monotonic):", round(t["steady_env_steps_per_s"]))
print("compile + warm-up overhead (s):", round(t["compile_overhead_s"], 1))
print("per-epoch wall (s):", t["epoch_wall_s"])
print("success on", s["n_episodes"], "held-out eps:", s["success_rate"], "| reached box:", s["reached_box_rate"], "| mean final dist:", round(s["mean_final_dist"], 3))
print("G0: watch results/videos/phase0_*.gif. Pass = the cube is lifted to the red target.")
EOF
echo "Next: bash scripts/99_publish.sh phase0   (then pull on the Mac)"
