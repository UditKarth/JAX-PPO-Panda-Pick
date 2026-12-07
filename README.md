# JAX PPO on MJX PandaPickCube

PPO written from scratch in JAX (`ppo.py`: `jit` / `vmap` / `lax.scan`, no Brax imports), trained on MuJoCo Playground's MJX `PandaPickCube` and matched against Brax PPO on an identical env, wrapper and schedule. A second experiment then trains with domain randomization and compares it to nominal training on a held-out friction × mass grid.

## Results (RTX 4090, WSL2, 24.58M env steps per run)

![our PPO, held-out episode](results/videos/phase1_ours_s0_ep100000.gif)

**Our PPO matches Brax PPO** on the same env, wrapper and schedule (`results/figures/g1.json`, 1024 held-out episodes per run):

| | Our PPO (seeds 0 / 1 / 2) | Brax PPO (seeds 0 / 1 / 2) |
|---|---|---|
| Success (cube within 5 cm of target) | 99.1 / 99.7 / 98.9% | 99.1 / 81.9 / 99.3% |
| Success within 2 cm | 91.5 / 88.2 / 95.5% | 91.0 / 37.0 / 84.9% |
| Steady env-steps/s | 131k / 144k / 129k | 127k / 142k / 137k |
| JIT compile + warm-up | 35 / 44 / 36 s | 64 / 71 / 70 s |
| Total wall-clock | 223 / 215 / 226 s | 258 / 244 / 250 s |

![learning curves](results/figures/phase1_curves.png)

- The task is learned as a phase transition: success stays at 0, then jumps to ~1 within one or two epochs, at a seed-dependent point (epoch 13–22 of 30 for ours, 13–30 for Brax). Brax seed 1 took off in the last epoch, so it explains nearly all of the gap in the table. With three seeds the claim is parity, not superiority; the episode-level McNemar and Wilcoxon tests in `g1.json` are conditional on these particular training runs.
- Per-step throughput is the same; ours compiles in about half the time, so it finishes 10–15% sooner.

**Domain randomization: no valid comparison, and the reason is the finding** (`results/figures/g2_ours.png`, Journal entries in the project vault):

- Training with cube mass ×U(0.5, 2) and cube/finger friction U(0.4, 1.2) failed on both seeds: nominal success 0%.
- Cause: at low friction and light mass, MJX with Playground's fast settings (5 solver iterations, 5 ms step) diverges. Just before it produces NaN, the cube spins at huge but finite angular velocity. One such sample moves PPO's running observation normaliser to mean 8e8, std 1e6 on those dims, after which every normal reading normalises to ~0 and the policy collapses. A guard that zeroes NaN rewards (kept in `ppo.py`) is not enough. Brax's PPO uses the same normaliser design.
- The nominal-trained policies stay at 94–100% success for friction ≥ 0.8 up to 2× cube mass, and degrade at 3× mass and at friction ≤ 0.4. At friction 0.2 many episodes end in simulator divergence, which counts as failure.

**Scaling with num_envs** (our PPO; same env-step budget and same number of gradient updates; `results/figures/sweep_table.{png,json}`):

| num_envs | Seeds | Steady env-steps/s | Total wall-clock | Wall-clock to 90% success |
|---|---|---|---|---|
| 512 | 2 | 49k | 559 s | 261 / 307 s |
| 2048 | 3 | 131k | 223 s | 124 / 167 / 130 s |
| 8192 | 2 | 260k | 123 s | never (see below) |

![num_envs sweep](results/figures/sweep_table.png)

- Throughput scales 2.7× from 512 to 2048 envs and 2.0× more at 8192. At 512 and 2048 learning takes off at the same env step (10.6–11.5M for 4 of 5 seeds), so the wall-clock gain is pure throughput.
- **8192 envs never learned, because of the schedule, not the learner.** Both learners copy Brax's schedule, which fully resets every env once per epoch, and an epoch is a fixed 819,200 env steps. At 8192 envs that is 100 steps per env, so no episode ever reached its end at step 150 (truncation fraction 0.0 in every epoch). The policy never experienced the last third of an episode, where the cube is carried into the target. The 8192 throughput number is valid; its learning result is not a statement about large batches.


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
bash scripts/03b_phase2_fallback_sweep.sh   # num_envs sweep (run here because DR gave no valid comparison)
bash scripts/99_publish.sh sweep
```

Then `git pull` on any other machine to get `results/`.

All timings use a monotonic clock (WSL2's `time.time()` stepped backwards mid-run). A run whose `config.json` lacks `"clock": "monotonic"` is moved to `runs/_superseded/` (and `results/runs_superseded/`) and retrained the next time a script needs it.

| Script | Trains | Writes to `results/` |
|---|---|---|
| `00_setup.sh` | – | `env.txt` (GPU, driver, versions, commit), `logs/setup*.log` |
| `01_phase0_reference.sh` | brax s0 | `phase0_summary.txt`, `runs/brax_dr-off_s0/`, `videos/phase0_*.gif`, `figures/normcheck.json` |
| `02_phase1_ours_vs_brax.sh` | ours s0–2, brax s1–2 | `figures/phase1_curves.{png,json}`, `figures/g1.json`, `videos/phase1_*.gif` |
| `03_phase2_dr.sh <trainer>` | nominal + DR, s0–1 | `figures/g2_<trainer>.{png,json}`, `videos/phase2_*.gif` |
| `03b_phase2_fallback_sweep.sh` | ours at 512 / 8192 envs, s0–1 | `figures/sweep_num_envs.{png,json}`, `figures/sweep_table.{png,json}` |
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
