"""The ONLY evaluation path. Every reported success number comes from here.

  python evaluate.py runs/ours_dr-off_s0/final.pkl --plan nominal --n 1024
  python evaluate.py runs/*/final.pkl --plan grid --n 64

An episode plan is a fixed list of (episode_seed, friction, mass_scale). The
same plan is used for every checkpoint, so results are paired across
checkpoints episode by episode. Episode seeds start at rig.EVAL_SEED_BASE.

Episodes run unwrapped (no auto-reset, fresh env.reset per episode) for
rig.EPISODE_LENGTH steps with the deterministic policy tanh(mean).
Success (rig.SUCCESS_TOL_M) is read from env state, not reward.

Writes, next to each checkpoint: eval_<plan>/episodes.jsonl and summary.json.
"""

from __future__ import annotations

import argparse
import itertools
import json
import pickle
from pathlib import Path

import rig

rig.env_flags()

import jax  # noqa: E402
import jax.numpy as jp  # noqa: E402
import numpy as np  # noqa: E402


def episode_plan(kind: str, n: int) -> list[tuple[int, float, float]]:
    s = rig.EVAL_SEED_BASE
    if kind == "nominal":
        return [(s + i, rig.NOMINAL_FRICTION, 1.0) for i in range(n)]
    if kind == "grid":
        # Same n seeds in every cell: a cell differs from another only in physics.
        return [
            (s + i, mu, ms)
            for mu, ms in itertools.product(rig.EVAL_FRICTIONS, rig.EVAL_MASS_SCALES)
            for i in range(n)
        ]
    raise ValueError(kind)


def make_policy(ck: dict, env):
    """Returns (apply(params, obs) -> action, params). apply depends only on the
    network shape, so one compiled runner serves every checkpoint of a learner."""
    if ck["algo"] == "ours":
        import ppo

        params = jax.tree_util.tree_map(jp.asarray, ck["params"])
        return ppo.deterministic_action, params
    if ck["algo"] == "brax":
        from brax.training.acme import running_statistics
        from brax.training.agents.ppo import networks as ppo_networks

        cfg = ck["ppo"]
        net = ppo_networks.make_ppo_networks(
            env.observation_size,
            env.action_size,
            preprocess_observations_fn=running_statistics.normalize if cfg["normalize_observations"] else (lambda x, y: x),
            policy_hidden_layer_sizes=cfg["policy_hidden"],
            value_hidden_layer_sizes=cfg["value_hidden"],
        )
        make_inf = ppo_networks.make_inference_fn(net)
        key = jax.random.PRNGKey(0)  # unused by the deterministic policy

        def apply(params, obs):
            return make_inf(params, deterministic=True)(obs, key)[0]

        return apply, jax.tree_util.tree_map(jp.asarray, ck["params"]["brax"])
    raise ValueError(ck["algo"])


_RUNNERS: dict = {}


def make_runner(env, policy_apply):
    """run(params, seeds, friction, mass) -> per-episode arrays.

    Cached per (env, policy_apply, network signature); jit then compiles once
    per batch size, not once per checkpoint.
    """
    from mujoco_playground._src.wrapper import BraxDomainRandomizationVmapWrapper

    import randomize

    box = env.mj_model.body("box").id

    @jax.jit
    def run(params, seeds, friction, mass):
        fn = randomize.make_fixed_randomizer(env.mj_model, friction, mass)
        venv = BraxDomainRandomizationVmapWrapper(env, fn)
        state = venv.reset(jax.vmap(jax.random.PRNGKey)(seeds))

        def step(carry, _):
            state, terminated, ret = carry
            nstate = venv.step(state, policy_apply(params, state.obs))
            alive = 1.0 - terminated
            ret = ret + alive * nstate.reward
            terminated = jp.maximum(terminated, nstate.done)
            return (nstate, terminated, ret), None

        z = jp.zeros(seeds.shape[0])
        (state, terminated, ret), _ = jax.lax.scan(step, (state, z, z), None, length=rig.EPISODE_LENGTH)
        box_pos = state.data.xpos[:, box]
        dist = jp.linalg.norm(box_pos - state.info["target_pos"], axis=-1)
        success = (dist < rig.SUCCESS_TOL_M) & (terminated == 0.0) & jp.isfinite(dist)
        return {
            "success": success,
            "final_dist": dist,
            "terminated": terminated,
            "return": ret,
            "reached_box": state.info["reached_box"],
            "box_z": box_pos[:, 2],
        }

    return run


def _runner_for(ck: dict, env):
    apply, params = make_policy(ck, env)
    key = (id(env), ck["algo"], tuple(ck["ppo"]["policy_hidden"]), tuple(ck["ppo"]["value_hidden"]), ck["ppo"]["normalize_observations"])
    if key not in _RUNNERS:
        _RUNNERS[key] = make_runner(env, apply)
    return _RUNNERS[key], params


def evaluate(ckpt_path: Path, plan_kind: str, n: int, batch: int, allow_rig_mismatch: bool = False, env=None) -> dict:
    with open(ckpt_path, "rb") as f:
        ck = pickle.load(f)
    if ck["rig_hash"] != rig.rig_hash() and not allow_rig_mismatch:
        raise RuntimeError(f"{ckpt_path}: rig hash {ck['rig_hash']} != current {rig.rig_hash()}")
    env = env or rig.make_env()
    run, params = _runner_for(ck, env)
    plan = episode_plan(plan_kind, n)
    rows = []
    for i in range(0, len(plan), batch):
        chunk = plan[i : i + batch]
        pad = batch - len(chunk)
        chunk_p = chunk + [chunk[-1]] * pad  # keep one compiled shape
        seeds, mu, ms = (np.array(c) for c in zip(*chunk_p))
        out = jax.device_get(run(params, jp.asarray(seeds, jp.uint32), jp.asarray(mu), jp.asarray(ms)))
        for j, (s, f, m) in enumerate(chunk):
            rows.append(
                {"episode_seed": int(s), "friction": float(f), "mass_scale": float(m), **{k: (bool(v[j]) if v.dtype == bool else float(v[j])) for k, v in out.items()}}
            )
    succ = np.array([r["success"] for r in rows])
    cells = {}
    for r in rows:
        cells.setdefault(f"mu={r['friction']}|m={r['mass_scale']}", []).append(r["success"])
    summary = {
        "checkpoint": str(ckpt_path),
        "algo": ck["algo"],
        "epoch": ck["epoch"],
        "env_steps": ck["env_steps"],
        "rig_hash": ck["rig_hash"],
        "plan": plan_kind,
        "n_episodes": len(rows),
        "success_rate": float(succ.mean()),
        "mean_final_dist": float(np.mean([r["final_dist"] for r in rows])),
        "terminated_rate": float(np.mean([r["terminated"] for r in rows])),
        "reached_box_rate": float(np.mean([r["reached_box"] for r in rows])),
        "cells": {k: float(np.mean(v)) for k, v in cells.items()} if plan_kind == "grid" else None,
        "seed_range": [plan[0][0], plan[-1][0]],
        "success_tol_m": rig.SUCCESS_TOL_M,
        "policy": "deterministic tanh(mean)",
    }
    outdir = ckpt_path.parent / f"eval_{plan_kind}" / ckpt_path.stem
    outdir.mkdir(parents=True, exist_ok=True)
    with open(outdir / "episodes.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpts", nargs="+", type=Path)
    p.add_argument("--plan", choices=["nominal", "grid"], default="nominal")
    p.add_argument("--n", type=int, default=1024, help="episodes (per cell for grid)")
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--allow-cpu", action="store_true")
    p.add_argument("--allow-rig-mismatch", action="store_true")
    a = p.parse_args()
    rig.gpu_or_die(a.allow_cpu)
    env = rig.make_env()
    for c in a.ckpts:
        s = evaluate(c, a.plan, a.n, min(a.batch, len(episode_plan(a.plan, a.n))), a.allow_rig_mismatch, env=env)
        print(json.dumps({k: v for k, v in s.items() if k != "cells"}))


if __name__ == "__main__":
    main()
