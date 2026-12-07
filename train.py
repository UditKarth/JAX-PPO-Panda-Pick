"""Train PandaPickCube with our PPO or Brax PPO on an identical env, wrapper and schedule.

  python train.py --algo ours --seed 0
  python train.py --algo brax --seed 0 --dr on

Writes runs/<algo>_dr-<off|on>_s<seed>/: config.json, metrics.jsonl,
ckpt_<epoch>.pkl (one per epoch, for learning curves) and final.pkl.
`--set key=value` overrides rig.PPO entries (smoke tests only; recorded in config.json).
"""

from __future__ import annotations

import argparse
import functools
import json
import pickle
import time
from pathlib import Path

import rig

rig.env_flags()

import jax  # noqa: E402
import numpy as np  # noqa: E402


def _to_numpy(tree):
    return jax.tree_util.tree_map(lambda x: np.asarray(x), tree)


def throughput(metrics_path: Path, sched: dict) -> dict:
    """Steady-state env-steps/s from monotonic per-epoch wall time.

    Epochs 1-2 are excluded (epoch 1 holds the JIT compile; Brax's epoch 2 was
    also slow in Phase 0). compile_overhead_s = total - steps / steady rate.
    """
    import statistics

    rows = [json.loads(l) for l in open(metrics_path)]
    per_epoch = sched["train_steps_per_epoch"] * sched["env_steps_per_train_step"]
    steady = [r["epoch_wall"] for r in rows if r["epoch"] >= 3]
    if not steady:
        return {}
    sps = per_epoch / statistics.median(steady)
    total = rows[-1]["wall"]
    return {
        "steady_env_steps_per_s": sps,
        "epoch_wall_s": [round(r["epoch_wall"], 3) for r in rows if r["epoch"] >= 1],
        "compile_overhead_s": total - sched["total_env_steps"] / sps,
    }


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=["ours", "brax"], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--dr", choices=["off", "on"], default="off")
    p.add_argument("--out", default="runs")
    p.add_argument("--tag", default="")
    p.add_argument("--set", action="append", default=[], help="override rig.PPO key=value")
    p.add_argument("--allow-cpu", action="store_true")
    return p.parse_args()


def main():
    a = parse()
    if a.seed >= rig.EVAL_SEED_BASE:
        raise ValueError("training seeds must stay below the eval seed range")
    backend = rig.gpu_or_die(a.allow_cpu)

    cfg = dict(rig.PPO)
    for kv in a.set:
        k, v = kv.split("=", 1)
        if k not in cfg:
            raise KeyError(f"unknown PPO key {k}")
        cfg[k] = type(cfg[k])(eval(v)) if isinstance(cfg[k], tuple) else type(cfg[k])(v)
    sched = rig.schedule(cfg)

    name = f"{a.algo}_dr-{a.dr}_s{a.seed}" + (f"_{a.tag}" if a.tag else "")
    out = Path(a.out) / name
    out.mkdir(parents=True, exist_ok=True)

    from mujoco_playground import wrapper

    import randomize

    env = rig.make_env()
    rand_fn = randomize.make_train_randomizer(env.mj_model) if a.dr == "on" else None

    meta = {
        "algo": a.algo,
        "seed": a.seed,
        "dr": a.dr,
        "tag": a.tag,
        "ppo": cfg,
        "schedule": sched,
        "overrides": a.set,
        "rig_hash": rig.rig_hash(),
        "rig": rig.rig_dict(),
        "backend": backend,
        "device": str(jax.devices()[0]),
        "matmul_precision": jax.config.jax_default_matmul_precision,
        # All timings use time.monotonic(): on WSL2, time.time() was seen to step
        # backwards mid-run (Phase 0: wall 192.2 s -> 187.5 s, Brax sps < 0).
        "clock": "monotonic",
        "nonfinite_guard": a.algo == "ours",  # ppo.py zeroes NaN rewards from MJX divergence
    }
    (out / "config.json").write_text(json.dumps(meta, indent=2, default=list))
    log = open(out / "metrics.jsonl", "w")
    t_start = time.monotonic()
    last = {"t": t_start}

    def save_ckpt(epoch: int, env_steps: int, params):
        ck = {"algo": a.algo, "rig_hash": rig.rig_hash(), "epoch": epoch, "env_steps": env_steps, "params": _to_numpy(params), "ppo": cfg}
        with open(out / f"ckpt_{epoch:03d}.pkl", "wb") as f:
            pickle.dump(ck, f)

    def log_row(epoch: int, env_steps: int, metrics: dict):
        # wall / epoch_wall: monotonic time since start / since the previous epoch
        # finished. Same definition for both learners (includes env reset and
        # checkpoint save), so their throughput is compared like for like.
        now = time.monotonic()
        row = {"epoch": epoch, "env_steps": env_steps, "wall": now - t_start, "epoch_wall": now - last["t"], **metrics}
        last["t"] = now
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)

    if a.algo == "ours":
        import ppo

        key = jax.random.PRNGKey(a.seed + 10_000)  # env/DR key, distinct from the learner's stream
        wfn = functools.partial(rand_fn, rng=jax.random.split(key, cfg["num_envs"])) if rand_fn else None
        wenv = wrapper.wrap_for_brax_training(env, rig.EPISODE_LENGTH, rig.ACTION_REPEAT, randomization_fn=wfn)
        def on_epoch(epoch, env_steps, params, metrics):
            save_ckpt(epoch, env_steps, params)
            log_row(epoch, env_steps, metrics)

        final, timing = ppo.train(wenv, cfg, sched, a.seed, on_epoch=on_epoch)
    else:
        from brax.training.agents.ppo import networks as ppo_networks
        from brax.training.agents.ppo import train as brax_ppo

        # Brax calls policy_params_fn (init + after each epoch) and then
        # progress_fn (after each epoch only, since run_evals=False).
        epoch_box = {"i": 0}

        def policy_params_fn(step, make_policy, params):
            save_ckpt(epoch_box["i"], int(step), {"brax": params})
            if epoch_box["i"] == 0:
                log_row(0, 0, {})
            epoch_box["i"] += 1

        def progress_fn(step, metrics):
            m = {k.replace("training/", ""): float(v) for k, v in metrics.items() if np.ndim(v) == 0}
            log_row(epoch_box["i"] - 1, int(step), m)

        # num_evals = n_epochs + 1 with num_resets_per_eval = 1 reproduces the
        # reference schedule (30 epochs, reset after each) and gives one
        # policy_params_fn call per epoch for learning curves.
        n_epochs = sched["n_epochs"]
        alt = dict(cfg, num_evals=n_epochs + 1, num_resets_per_eval=1)
        assert rig.schedule(alt)["total_env_steps"] == sched["total_env_steps"], (rig.schedule(alt), sched)
        t0 = time.monotonic()
        brax_ppo.train(
            environment=env,
            num_timesteps=cfg["num_timesteps"],
            num_evals=n_epochs + 1,
            num_resets_per_eval=1,
            run_evals=False,
            episode_length=rig.EPISODE_LENGTH,
            action_repeat=rig.ACTION_REPEAT,
            num_envs=cfg["num_envs"],
            batch_size=cfg["batch_size"],
            num_minibatches=cfg["num_minibatches"],
            unroll_length=cfg["unroll_length"],
            num_updates_per_batch=cfg["num_updates_per_batch"],
            discounting=cfg["discounting"],
            learning_rate=cfg["learning_rate"],
            entropy_cost=cfg["entropy_cost"],
            reward_scaling=cfg["reward_scaling"],
            clipping_epsilon=cfg["clipping_epsilon"],
            gae_lambda=cfg["gae_lambda"],
            normalize_observations=cfg["normalize_observations"],
            network_factory=functools.partial(
                ppo_networks.make_ppo_networks,
                policy_hidden_layer_sizes=cfg["policy_hidden"],
                value_hidden_layer_sizes=cfg["value_hidden"],
            ),
            seed=a.seed,
            wrap_env_fn=wrapper.wrap_for_brax_training,
            randomization_fn=rand_fn,
            progress_fn=progress_fn,
            policy_params_fn=policy_params_fn,
        )
        timing = {"total_seconds_incl_compile": time.monotonic() - t0}

    timing["wall_seconds"] = time.monotonic() - t_start
    timing.update(throughput(out / "metrics.jsonl", sched))
    meta["timing"] = timing
    (out / "config.json").write_text(json.dumps(meta, indent=2, default=list))
    last = sorted(out.glob("ckpt_*.pkl"))[-1]
    (out / "final.pkl").write_bytes(last.read_bytes())
    print("done", out, timing, flush=True)


if __name__ == "__main__":
    main()
