"""Single source of truth for every interface fact of this project.

Every value here was read from the installed source of the pinned stack
(mujoco_playground 0.2.0 = tag v0.2.0, brax 0.14.2, mujoco 3.6.0, jax 0.9.1;
see pyproject.toml), not from
docs. `make_env()` asserts them at load, and every checkpoint stores
`rig_hash()` so a checkpoint trained against a different rig cannot be
evaluated silently.
"""

from __future__ import annotations

import hashlib
import json
import os

# --- Pinned stack -----------------------------------------------------------
PLAYGROUND_VERSION = "0.2.0"  # git tag v0.2.0 (last release with JAX/MJX envs)
BRAX_VERSION = "0.14.2"
MUJOCO_VERSION = "3.6.0"
JAX_VERSION = "0.9.1"

# --- Env --------------------------------------------------------------------
ENV_NAME = "PandaPickCube"
IMPL = "jax"  # 0.2.0 defaults to 'warp'; we need MJX so physics jits with the learner
CTRL_DT = 0.02  # 50 Hz control
SIM_DT = 0.005
EPISODE_LENGTH = 150  # control steps = 3.0 s
ACTION_REPEAT = 1
OBS_DIM = 66
ACTION_DIM = 8  # 7 arm joint-target deltas + 1 gripper, each in [-1, 1] x 0.04

# --- Success (the env defines none; pre-registered 2026-12-06) ---------------
# Success = cube centre within SUCCESS_TOL_M of the target at the final control
# step, and the episode never terminated (out of bounds / NaN). Targets are
# 0.2-0.4 m above the table, so pushing cannot pass.
SUCCESS_TOL_M = 0.05

# --- Domain randomisation (training ranges) ---------------------------------
# MuJoCo combines a contact pair's friction with max() at equal priority, so
# friction goes on the cube AND both finger pads, else the pads' 1.0 dominates.
FRICTION_GEOMS = ("box", "left_finger_pad", "right_finger_pad")
DR_FRICTION_RANGE = (0.4, 1.2)  # sliding friction, absolute
DR_MASS_SCALE_RANGE = (0.5, 2.0)  # multiplies the nominal 0.096 kg cube
NOMINAL_FRICTION = 1.0
NOMINAL_BOX_MASS = 0.096

# --- Held-out eval grid -----------------------------------------------------
EVAL_FRICTIONS = (0.2, 0.4, 0.8, 1.2, 1.6)
EVAL_MASS_SCALES = (0.5, 1.0, 2.0, 3.0)
EVAL_SEED_BASE = 100_000  # training seeds count up from 0; eval never overlaps

# --- Reference PPO config (playground config/manipulation_params.py) --------
PPO = dict(
    num_timesteps=20_000_000,
    num_envs=2048,
    batch_size=512,
    num_minibatches=32,
    unroll_length=10,
    num_updates_per_batch=8,
    discounting=0.97,
    learning_rate=1e-3,
    entropy_cost=2e-2,
    reward_scaling=1.0,
    clipping_epsilon=0.3,
    gae_lambda=0.95,
    normalize_observations=True,
    policy_hidden=(32, 32, 32, 32),
    value_hidden=(256, 256, 256, 256, 256),
    # Brax splits training into num_evals-1 blocks of num_resets_per_eval
    # epochs, with a full env reset after each epoch. The reference uses
    # num_evals=4, num_resets_per_eval=10 -> 30 epochs x 5 training steps
    # x 163,840 env steps = 24.58M env steps (not 20M).
    num_evals=4,
    num_resets_per_eval=10,
)


def schedule(cfg: dict = PPO) -> dict:
    """Brax's epoch arithmetic, reproduced so both learners run identical budgets."""
    import math

    steps_per_train_step = (
        cfg["batch_size"] * cfg["unroll_length"] * cfg["num_minibatches"] * ACTION_REPEAT
    )
    n_blocks = max(cfg["num_evals"] - 1, 1)
    resets = max(cfg["num_resets_per_eval"], 1)
    train_steps_per_epoch = math.ceil(
        cfg["num_timesteps"] / (n_blocks * steps_per_train_step * resets)
    )
    n_epochs = n_blocks * resets
    return dict(
        env_steps_per_train_step=steps_per_train_step,
        train_steps_per_epoch=train_steps_per_epoch,
        n_epochs=n_epochs,
        total_env_steps=n_epochs * train_steps_per_epoch * steps_per_train_step,
        unrolls_per_train_step=cfg["batch_size"] * cfg["num_minibatches"] // cfg["num_envs"],
    )


def rig_dict() -> dict:
    return {
        k: v
        for k, v in globals().items()
        if k.isupper() and isinstance(v, (str, int, float, tuple, dict))
    }


def rig_hash() -> str:
    """Hash of the facts a checkpoint depends on (eval-only settings excluded)."""
    d = {k: v for k, v in rig_dict().items() if not k.startswith("EVAL_")}
    blob = json.dumps(d, sort_keys=True, default=list).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def check_versions() -> None:
    import importlib.metadata as md

    got = {
        "playground": md.version("playground"),
        "brax": md.version("brax"),
        "mujoco": md.version("mujoco"),
        "jax": md.version("jax"),
    }
    want = {
        "playground": PLAYGROUND_VERSION,
        "brax": BRAX_VERSION,
        "mujoco": MUJOCO_VERSION,
        "jax": JAX_VERSION,
    }
    bad = {k: (got[k], want[k]) for k in want if got[k] != want[k]}
    if bad:
        raise RuntimeError(f"Stack drift (installed, pinned): {bad}")


def make_env():
    """Load PandaPickCube with MJX and assert every rig fact against it."""
    from mujoco.mjx._src.types import Impl
    from mujoco_playground import registry

    check_versions()
    env = registry.load(ENV_NAME, config_overrides={"impl": IMPL})
    assert env.mjx_model.impl == Impl.JAX, env.mjx_model.impl
    assert abs(env.dt - CTRL_DT) < 1e-9, env.dt
    assert abs(env.sim_dt - SIM_DT) < 1e-9, env.sim_dt
    assert env._config.episode_length == EPISODE_LENGTH
    assert env._config.action_repeat == ACTION_REPEAT
    assert env.observation_size == OBS_DIM, env.observation_size
    assert env.action_size == ACTION_DIM, env.action_size
    m = env.mj_model
    assert abs(m.body_mass[m.body("box").id] - NOMINAL_BOX_MASS) < 1e-6
    for g in FRICTION_GEOMS:
        assert m.geom_friction[m.geom(g).id][0] == NOMINAL_FRICTION, g
    assert m.npair == 0, "explicit contact pairs would override the max() rule"
    return env


def gpu_or_die(allow_cpu: bool = False) -> str:
    import jax

    backend = jax.default_backend()
    if backend != "gpu" and not allow_cpu:
        raise RuntimeError(
            f"JAX backend is {backend!r}. On WSL2 try `unset LD_LIBRARY_PATH`; "
            "pass --allow-cpu only for smoke tests."
        )
    return backend


def env_flags() -> None:
    """XLA/MuJoCo env vars Playground's own launcher sets. Call before importing jax."""
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    flags = os.environ.get("XLA_FLAGS", "")
    if "triton_gemm_any" not in flags:
        os.environ["XLA_FLAGS"] = flags + " --xla_gpu_triton_gemm_any=True"
