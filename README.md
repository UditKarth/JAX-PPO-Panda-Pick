# JAX PPO on MJX PandaPickCube

PPO written from scratch in JAX (`ppo.py`: `jit` / `vmap` / `lax.scan`, no Brax imports), trained on MuJoCo Playground's MJX `PandaPickCube` and matched against Brax PPO on an identical env, wrapper and schedule. A second experiment then trains with domain randomization and compares it to nominal training on a held-out friction × mass grid.

*Results: pending (first GPU runs not done yet).*

## Running it (GPU box)

Each step is one script. Every script is safe to re-run: finished training runs are skipped. All output that is meant to be shared lands in `results/`, which is committed. Per-epoch checkpoints stay in `runs/`, which is git-ignored.

```bash
git pull
bash scripts/00_setup.sh                 # once: uv env with CUDA JAX, GPU check, tests
bash scripts/01_phase0_reference.sh      # Brax reference: throughput, success, GIFs (gate G0)
bash scripts/99_publish.sh phase0        # commit + push results/
bash scripts/02_phase1_ours_vs_brax.sh   # 3 seeds each, curves, G1 verdict
bash scripts/99_publish.sh phase1
bash scripts/03_phase2_dr.sh ours        # or: brax, if G1 failed
bash scripts/99_publish.sh phase2
# only if Phase 1 overran instead of 03:
bash scripts/03b_phase2_fallback_sweep.sh
```

Then `git pull` on any other machine to get `results/`.

All timings use a monotonic clock (WSL2's `time.time()` stepped backwards mid-run). A run whose `config.json` lacks `"clock": "monotonic"` is moved to `runs/_superseded/` (and `results/runs_superseded/`) and retrained the next time a script needs it.

| Script | Trains | Writes to `results/` |
|---|---|---|
| `00_setup.sh` | – | `env.txt` (GPU, driver, versions, commit), `logs/setup*.log` |
| `01_phase0_reference.sh` | brax s0 | `phase0_summary.txt`, `runs/brax_dr-off_s0/`, `videos/phase0_*.gif`, `figures/normcheck.json` |
| `02_phase1_ours_vs_brax.sh` | ours s0–2, brax s1–2 | `figures/phase1_curves.{png,json}`, `figures/g1.json`, `videos/phase1_*.gif` |
| `03_phase2_dr.sh <trainer>` | nominal + DR, s0–1 | `figures/g2_<trainer>.{png,json}`, `videos/phase2_*.gif` |
| `03b_phase2_fallback_sweep.sh` | brax at 512 / 8192 envs | `figures/sweep_num_envs.{png,json}` |
| `99_publish.sh <label>` | – | commits and pushes `results/` (refuses if code is uncommitted) |

Every run's folder in `results/runs/<algo>_dr-<off|on>_s<seed>/` holds `config.json` (full config, rig hash, device, timing), `metrics.jsonl` (per epoch: losses, env-steps/s, wall-clock), `final.pkl` (final policy) and `eval_*/final/{summary.json,episodes.jsonl}`. Logs of every command are in `results/logs/`.

**Requirements:** NVIDIA GPU, WSL2 or Linux, `git` and `rsync`. GIF rendering needs `libosmesa6` (`sudo apt-get install -y libosmesa6`); setup reports anything missing. `uv` is installed to `~/.local/bin` if absent, and the scripts add that folder to `PATH` themselves.

## Layout

| File | Role |
|---|---|
| `rig.py` | Single source of truth: env facts, success definition, DR ranges, eval grid, reference PPO config, pinned versions. Asserted at env load; every checkpoint stores its hash. |
| `ppo.py` | Our PPO. Each Brax detail it reproduces is listed in the docstring. |
| `train.py` | `--algo ours\|brax --seed N --dr off\|on`. Same Playground wrapper and 30-epoch schedule for both learners. |
| `randomize.py` | Cube mass + cube/finger-pad friction on a batched `mjx.Model`. |
| `evaluate.py` | The only eval path: fixed paired episode plans, held-out seeds ≥ 100000, deterministic policy, success from env state. |
| `curves.py`, `analyze.py` | Learning curves, time to threshold, G1/G2 statistics, normaliser check. |
| `render.py` | MJX rollout → CPU MuJoCo replay → GIF. |

## Definitions (pre-registered)

- **Success:** cube centre within 5 cm of the target at step 150 (3 s), with no early termination. The target is 0.2–0.4 m above the table, so pushing can't pass.
- **Budget:** the Playground reference config (2048 envs, 32 × 512 minibatches, unroll 10, 8 epochs) runs **24.58M** env steps (30 epochs × 5 × 163,840), not the nominal 20M. Both learners run exactly that.
- **DR:** friction μ ~ U(0.4, 1.2) on the cube *and* both finger pads, and cube mass × U(0.5, 2.0). MuJoCo takes the max of the two geoms' friction for a contact, so randomizing the cube alone would be masked by the pads' 1.0 (`tests/test_env.py` checks this).
- **G2 metric:** mean success over grid cells outside the training ranges, DR vs nominal, paired per episode, exact McNemar.
- **MJX divergence:** at low friction and light cube mass, MJX (5 solver iterations, 5 ms step) sometimes produces NaN states. The env ends those episodes and resets, but returns a NaN reward. Our PPO zeroes and counts such rewards (`nonfinite_reward_frac` in `metrics.jsonl`); Brax has no such guard. Evaluation counts a diverged episode as a failure, and `episodes.jsonl` marks it `terminated`.

## Pinned stack

`playground==0.2.0` is the last release with the JAX/MJX envs (1.x is PyTorch). Its dependencies are pinned to what was current at its release (2026-03-16): jax 0.9.1, mujoco 3.6.0, brax 0.14.2, flax 0.12.5. Newer jax removed an API that brax 0.14.2 calls. See `pyproject.toml` / `uv.lock`; `rig.check_versions()` refuses to run on drift.
